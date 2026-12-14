"""Plots for radar-column comparisons and top-down views of real predictions."""
import csv
from datetime import datetime, timezone
from itertools import groupby
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
from matplotlib import dates as mdates, pyplot as plt
import numpy as np
from PIL import Image
from scipy.ndimage import rotate, shift

from evaluate_real import HEIGHTS, RANGES, VOXEL
from solar_position import sun_direction


def parse_time(value):
    dt = datetime.fromisoformat(value.replace('Z', '+00:00'))
    return dt.astimezone(timezone.utc) if dt.tzinfo else dt.replace(tzinfo=timezone.utc)


def optional_float(value):
    return float(value) if value not in (None, '') else np.nan


def read_era5(path, pressure=False):
    if not path:
        return {}
    result = {}
    with path.open(newline='', encoding='utf-8-sig') as stream:
        for row in csv.DictReader(stream):
            time = next((row[key] for key in ('valid_time', 'time', 'time_utc', 'era5_time_utc', 'timestamp') if row.get(key)), None)
            if not time:
                raise ValueError(f'{path}: expected an ERA5 UTC time column')
            time = parse_time(time)
            if pressure:
                p = next((row[key] for key in ('pressure_level', 'pressure_hpa', 'level') if row.get(key)), None)
                if p is None:
                    raise ValueError(f'{path}: expected an ERA5 pressure level in hPa')
                z = optional_float(row['z']) / 9.80665 - 85  # Geopotential height, relative to site
                t = optional_float(row['t'])
                rho = float(p) * 100 / (287.05 * t) if t > 0 else np.nan
                lwc = optional_float(row['clwc']) * rho * 1000
                result.setdefault(time, []).append((z, lwc))
            else:
                result[time] = optional_float(row['tclw'])
    return result


def time_mesh(ax, times, heights, values, norm):
    """Avoid painting predictions or observations through missing time intervals."""
    if not len(heights):
        return
    days = np.array(mdates.date2num(times))
    edges = np.flatnonzero(np.diff(days) > 90 / 86400) + 1
    for indices in np.split(np.arange(len(times)), edges):
        stamps = days[indices]
        if len(stamps) == 1:
            stamps = stamps[0] + np.array([-15, 15]) / 86400
            vals = values[indices].T
            ax.pcolormesh(stamps, bin_edges(heights), vals, vmin=0, vmax=norm, cmap='viridis', shading='flat')
        else:
            ax.pcolormesh(stamps, heights, values[indices].T, vmin=0, vmax=norm, cmap='viridis', shading='nearest')


def bin_edges(values):
    values = np.asarray(values)
    if len(values) == 1:
        return values[0] + np.array([-15, 15])
    return np.r_[values[0] - (values[1] - values[0]) / 2,
                 (values[1:] + values[:-1]) / 2, values[-1] + (values[-1] - values[-2]) / 2]


def plot_series(ax, times, values, label, **style):
    gaps = np.flatnonzero(np.diff(mdates.date2num(times)) > 90 / 86400) + 1
    for j, indices in enumerate(np.split(np.arange(len(times)), gaps)):
        ax.plot(np.asarray(times)[indices], np.asarray(values)[indices], label=label if j == 0 else None,
                marker='.', markersize=2, **style)


def make_radar_figures(records, output, era5_single=None, era5_pressure=None):
    era_single = read_era5(era5_single)
    era_pressure = read_era5(era5_pressure, pressure=True)
    directory = output / 'radar'
    directory.mkdir(exist_ok=True)
    for hour, group in groupby(records, key=lambda row: row['sample_id'][:11]):
        rows = list(group)
        times = [parse_time(row['image_time_utc']) for row in rows]
        obs_times = [parse_time(row['cloudnet_time_utc'] or row['image_time_utc']) for row in rows]
        heights = sorted({h for row in rows for h in row['height_m_agl']})
        height_index = {h: i for i, h in enumerate(heights)}
        observed = np.full((len(rows), len(heights)), np.nan)
        for i, row in enumerate(rows):
            indices = [height_index[h] for h in row['height_m_agl']]
            observed[i, indices] = [optional_float(value) for value in row['lwc_cloudnet_g_m3']]
        model = np.asarray([row['model_lwc_g_m3'] for row in rows])
        scale = np.concatenate((model.ravel(), observed[np.isfinite(observed)]))
        scale = max(.05, np.percentile(scale[scale > 0], 99)) if (scale > 0).any() else .05
        era_time = times[0].replace(minute=0, second=0, microsecond=0)
        matching_era = {time: val for time, val in era_single.items() if abs((time - era_time).total_seconds()) <= 3600}
        era_profiles = {time: val for time, val in era_pressure.items() if abs((time - era_time).total_seconds()) <= 3600}
        fig, axes = plt.subplots(4 if era_profiles else 3, 1, sharex=True, figsize=(11, 9), layout='constrained')
        time_mesh(axes[0], times, HEIGHTS, model, scale)
        time_mesh(axes[1], obs_times, heights, observed, scale)
        axes[0].set_title('Cloud4D | radar column')
        axes[1].set_title('Cloudnet | LWC retrieval')
        if era_profiles:
            era_times = sorted(era_profiles)
            if len(era_times) >= 2:
                edges = bin_edges(mdates.date2num(era_times))
            else:
                edges = mdates.date2num(era_times)[0] + np.array([-.5, .5]) / 24
            for j, timestamp in enumerate(era_times):
                points = sorted((z, v) for z, v in era_profiles[timestamp] if np.isfinite(z) and np.isfinite(v))
                if len(points) >= 2:
                    z, lwc = np.array(points).T
                    axes[2].pcolormesh(edges[j:j + 2], bin_edges(z), lwc[:, None],
                                       vmin=0, vmax=scale, cmap='viridis', shading='flat')
            axes[2].set_title('ERA5 | hourly pressure layers (independent reference)')
        for ax in axes[:-1]:
            ax.set(ylim=(0, 4000), ylabel='Height AGL (m)')
        fig.colorbar(plt.cm.ScalarMappable(norm=plt.Normalize(0, scale), cmap='viridis'),
                     ax=list(axes[:-1]), label='LWC (g/m³)')
        plot_series(axes[-1], times, [row['prediction']['lwp_kg_m2'] for row in rows], 'Cloud4D')
        plot_series(axes[-1], obs_times, [optional_float(row['cloudnet']['lwp_kg_m2']) for row in rows], 'Cloudnet')
        if matching_era:
            timestamps = sorted(matching_era)
            axes[-1].plot(timestamps, [matching_era[t] for t in timestamps],
                          's--', label='ERA5 total-column tclw', drawstyle='steps-mid')
        axes[-1].set(ylabel='LWP (kg/m²)', xlabel='Time (UTC)')
        axes[-1].set_xlim(mdates.date2num(min(times[0], obs_times[0])) - 60 / 86400,
                          mdates.date2num(max(times[-1], obs_times[-1])) + 60 / 86400)
        axes[-1].xaxis.set_major_formatter(mdates.DateFormatter('%H:%M', tz=timezone.utc))
        axes[-1].legend(loc='upper right')
        fig.suptitle(f'Chilbolton | {times[0]:%Y-%m-%d %H:00} UTC')
        fig.savefig(directory / f'{hour}_lwc_lwp.png', dpi=135)
        plt.close(fig)


def read_satellite_cases(path):
    if not path:
        return {}
    cases = {}
    with path.open(newline='', encoding='utf-8-sig') as stream:
        for row in csv.DictReader(stream):
            sample_id = row['sample_id']
            if sample_id in cases:
                raise ValueError(f'{path}: duplicate satellite sample {sample_id}')
            image = (path.parent / row['crop_path']).resolve()
            if not image.is_file():
                raise FileNotFoundError(image)
            bearing = optional_float(row.get('model_x_bearing_deg'))
            start = parse_time(row['acquisition_utc'])
            end_value = row.get('acquisition_end_utc')
            end = parse_time(end_value) if end_value else None
            if end is not None and end < start:
                raise ValueError(f'{path}: satellite acquisition window ends before it starts for {sample_id}')
            cases[sample_id] = dict(image=image, sensor=row['sensor'], time=start, end_time=end,
                                    bearing=float(bearing) if np.isfinite(bearing) else None)
    return cases


def top_down_render(volume, sun):
    """Orthographic single-scattering preview with sun-path optical depth."""
    # Geometric-optics extinction for a fixed 10-micrometer effective droplet radius.
    optical = (3 / (2 * 1000 * 10e-6)) * VOXEL * volume
    sun_column = np.zeros(volume.shape[:2], dtype=np.float32)
    brightness = np.zeros_like(sun_column)
    transmission = np.ones_like(sun_column)
    above_horizon = sun[2] > .05
    displacement = -sun[:2] / max(sun[2], .05)
    for grid_z in range(volume.shape[2] - 1, -1, -1):
        tau = optical[:, :, grid_z]
        if above_horizon:
            sun_column = shift(sun_column, displacement, order=1, mode='constant', cval=0, prefilter=False)
            illumination = .30 + .70 * np.exp(-(sun_column + tau / 2) / sun[2])
            sun_column += tau
        else:
            illumination = .35
        throughput = np.exp(-tau)
        brightness += transmission * (1 - throughput) * illumination
        transmission *= throughput
    surface = .10 + .12 * np.exp(-sun_column / sun[2]) if above_horizon else .11
    return np.clip(brightness + transmission * surface, 0, 1) ** (1 / 2.2)


def save_views(volume, cameras, sample_id, output, satellite=None):
    timestamp = datetime.strptime(sample_id, '%Y%m%d_%H%M%S').replace(tzinfo=timezone.utc)
    bearing = satellite['bearing'] if satellite else None
    sun = sun_direction(timestamp, bearing if bearing is not None else 90.)
    rendered = top_down_render(volume, sun)
    model_extent = (*RANGES[0], *RANGES[1])
    if satellite and bearing is not None:
        rendered = rotate(rendered.T, bearing - 90., reshape=False, order=1, cval=np.nan)
    else:
        rendered = rendered.T
    fig, axes = plt.subplots(1, 2 if satellite else 1, squeeze=False, figsize=(10 if satellite else 5, 5),
                             layout='constrained')
    axes[0, 0].imshow(rendered, origin='lower', extent=model_extent, cmap='gray', vmin=0, vmax=1)
    axes[0, 0].set_title('Cloud4D | orthographic cloud render')
    axes[0, 0].set(xlabel='East (m)' if bearing is not None else 'Model x (m)',
                   ylabel='North (m)' if bearing is not None else 'Model y (m)')
    if satellite:
        start, end = satellite['time'], satellite['end_time']
        if end is None:
            delta = (start - timestamp).total_seconds()
            time_label = f'{start:%H:%M:%S} UTC ({delta:+.0f} s)'
        else:
            time_label = f'{start:%H:%M}–{end:%H:%M} UTC (granule window)'
        with Image.open(satellite['image']) as image:
            axes[0, 1].imshow(image.convert('RGB'), extent=model_extent)
        axes[0, 1].set_title(f"{satellite['sensor']} | {time_label}")
        axes[0, 1].set(xlabel='East (m)', ylabel='North (m)')
    fig.suptitle(f'{timestamp:%Y-%m-%d %H:%M:%S} UTC' +
                 (' | solar direction assumes +x east' if bearing is None else ''))
    fig.savefig(output / 'top_down.png', dpi=150)
    plt.close(fig)

    fig, axes = plt.subplots(2, 3, figsize=(10, 6), layout='constrained')
    for i, path in enumerate(cameras):
        ax = axes[i % 2, i // 2]
        with Image.open(path) as image:
            ax.imshow(image.convert('RGB'))
        ax.set_title(f"Pair {i // 2 + 1} | {'left' if i % 2 == 0 else 'right'}")
        ax.axis('off')
    fig.savefig(output / 'cameras.png', dpi=120)
    plt.close(fig)

    fig, axes = plt.subplots(1, 3, figsize=(12, 4), layout='constrained')
    axes[0].imshow(volume.sum(axis=0).T * VOXEL, origin='lower', extent=(*RANGES[1], *RANGES[2]))
    axes[1].imshow(volume.sum(axis=1).T * VOXEL, origin='lower', extent=(*RANGES[0], *RANGES[2]))
    lwp = axes[2].imshow(volume.sum(axis=2).T * VOXEL, origin='lower', extent=model_extent)
    axes[0].set(xlabel='Model y (m)', ylabel='Height AGL (m)', title='Side view | x-integrated')
    axes[1].set(xlabel='Model x (m)', ylabel='Height AGL (m)', title='Side view | y-integrated')
    axes[2].set(xlabel='Model x (m)', ylabel='Model y (m)', title='Top-down LWP')
    fig.colorbar(lwp, ax=axes[2], label='LWP (kg/m²)')
    fig.savefig(output / 'orthographic.png', dpi=145)
    plt.close(fig)
