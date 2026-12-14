"""Compare the production update helper against real larger-batch Adam.

Uses a three-sample epoch deliberately: accumulation=4 must cross epochs
without flushing a short batch. Run as separate processes for counts 1 and 4.
"""
import argparse
import copy
import json
from pathlib import Path
import sys

import torch
from accelerate import Accelerator
from accelerate.utils import GradientAccumulationPlugin
from torch.utils.data import DataLoader, TensorDataset

root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root / 'src'))
from train import _backward_and_update

parser = argparse.ArgumentParser()
parser.add_argument('--accumulation', type=int, required=True)
args = parser.parse_args()
count = args.accumulation
torch.manual_seed(7)
torch.set_num_threads(1)
model = torch.nn.Linear(3, 1).double()
reference = copy.deepcopy(model)
features = torch.tensor([[1., 2., 3.], [-1., 0.5, 0.2], [0.4, -2., 1.]], dtype=torch.float64)
targets = torch.tensor([[0.2], [-0.6], [1.3]], dtype=torch.float64)
accelerator = Accelerator(cpu=True, mixed_precision='no', step_scheduler_with_optimizer=False,
    gradient_accumulation_plugin=GradientAccumulationPlugin(num_steps=count, sync_with_dataloader=False,
                                                           adjust_scheduler=False))
optimizer = torch.optim.Adam(model.parameters(), lr=0.02)
reference_optimizer = torch.optim.Adam(reference.parameters(), lr=0.02)
scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=3)
reference_scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(reference_optimizer, T_max=3)
loader = DataLoader(TensorDataset(features, targets), batch_size=1, shuffle=False)
model, optimizer, loader, scheduler = accelerator.prepare(model, optimizer, loader, scheduler)
optimizer.zero_grad()
updates = microbatches = epochs = 0
window_x, window_y = [], []
last_parameters = [p.detach().clone() for p in model.parameters()]
observed = []
while updates < 3:
    epochs += 1
    for x, y in loader:
        microbatches += 1
        window_x.append(x)
        window_y.append(y)
        with accelerator.accumulate(model):
            loss = torch.nn.functional.mse_loss(model(x), y)
            norm = _backward_and_update(accelerator, model, optimizer, loss, 1.0)
        if not accelerator.sync_gradients:
            assert norm is None
            for parameter, previous in zip(model.parameters(), last_parameters):
                torch.testing.assert_close(parameter, previous, rtol=0, atol=0)
                assert parameter.grad is not None
            continue
        updates += 1
        assert microbatches == updates * count, 'Premature optimizer update at epoch boundary'
        assert len(window_x) == count
        reference_optimizer.zero_grad()
        reference_loss = torch.nn.functional.mse_loss(reference(torch.cat(window_x)), torch.cat(window_y))
        reference_loss.backward()
        reference_norm = torch.nn.utils.clip_grad_norm_(reference.parameters(), 1.0)
        reference_optimizer.step()
        reference_scheduler.step()
        scheduler.step()
        torch.testing.assert_close(norm, reference_norm, rtol=1e-10, atol=1e-12)
        for parameter, expected in zip(model.parameters(), reference.parameters()):
            torch.testing.assert_close(parameter, expected, rtol=1e-10, atol=1e-12)
            assert parameter.grad is None, 'Gradients were not cleared after update'
            assert int(optimizer.state[parameter]['step'].item()) == updates
        assert optimizer.param_groups[0]['lr'] == reference_optimizer.param_groups[0]['lr']
        assert scheduler.scheduler.last_epoch == updates
        last_parameters = [p.detach().clone() for p in model.parameters()]
        window_x.clear()
        window_y.clear()
        observed.append(dict(update=updates, microbatches=microbatches, gradient_norm=norm.item(),
                             lr=optimizer.param_groups[0]['lr']))
        if updates == 3:
            break
assert microbatches == 3 * count
assert optimizer.param_groups[0]['lr'] == 0
result = dict(passed=True, accumulation=count, epoch_length=3, epochs=epochs,
              optimizer_updates=updates, microbatches=microbatches,
              larger_batch_equivalence=True, update_trace=observed)
(root / 'logs').mkdir(exist_ok=True)
(root / f'logs/accumulation_regression_{count}.json').write_text(json.dumps(result, indent=2) + '\n')
print(json.dumps(result, indent=2))
