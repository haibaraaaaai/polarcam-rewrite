"""Read-only inspection/export of experimental moving-sample results."""
import json
from pathlib import Path
import tkinter as tk
from tkinter import ttk, filedialog, messagebox

import numpy as np
from PIL import Image, ImageTk, ImageDraw
from matplotlib.figure import Figure
from matplotlib.backends.backend_agg import FigureCanvasAgg

from . import intensity_spots
from .acquisition_helpers import preview_u8


def plot_image(figure):
    figure.tight_layout(pad=1)
    canvas = FigureCanvasAgg(figure)
    canvas.draw()
    return ImageTk.PhotoImage(Image.fromarray(np.asarray(canvas.buffer_rgba()).copy()))


def save_tracks(path, data, source, fps):
    """Export rejected candidates as well as accepted tracks, with provenance."""
    metadata = {k: data[k] for k in ('settings', 'pairs', 'message', 'reliable', 'tracks',
                                    'count', 'origin', 'clipping_source', 'raw_verified', 'full_scale')}
    metadata.update(source_stack=str(Path(source).resolve()), fps=fps,
                    channel_order=['I0', 'I90', 'I45', 'I135'],
                    channel_values='Original saved pixels; no further background subtraction',
                    stage_reference='Frame 1; translation only; temporal minimum used only for registration',
                    selection='See track reasons; no manual relabelling or dimmest-frame selection')
    path = Path(path)
    temporary = path.with_suffix(path.suffix+'.tmp')
    try:
        with temporary.open('wb') as output:
            np.savez(output, pose=data['pose'], centers=data['centers'], channels=data['channels'],
                     match_errors=data['match_errors'], accepted_track_indices=data['selected_indices'],
                     observed=data.get('observed', np.empty((data['count'], 0, 2))),
                     inside=data.get('inside', np.empty((data['count'], 0), bool)),
                     positive=data.get('positive', np.empty((data['count'], 0), bool)),
                     metadata_json=np.asarray(json.dumps(metadata, allow_nan=False)))
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def open_inspector(parent, data, frame_at, fps, source):
    window = tk.Toplevel(parent)
    window.title('Moving sample — stage and tracks (experimental)')
    window.geometry('1130x940')
    # Scrollable content keeps all plots reachable on laptop displays.
    canvas = tk.Canvas(window, highlightthickness=0)
    scroll = ttk.Scrollbar(window, command=canvas.yview)
    scroll.pack(side=tk.RIGHT, fill=tk.Y)
    canvas.pack(fill=tk.BOTH, expand=True)
    canvas.configure(yscrollcommand=scroll.set)
    content = ttk.Frame(canvas, padding=8)
    item = canvas.create_window((0, 0), window=content, anchor='nw')
    content.bind('<Configure>', lambda e: canvas.configure(scrollregion=canvas.bbox('all')))
    canvas.bind('<Configure>', lambda e: canvas.itemconfigure(item, width=e.width))
    ttk.Label(content, text=data['message'], wraplength=1050, justify=tk.LEFT).pack(fill=tk.X)
    ttk.Label(content, text=f"{Path(source).name}\n{data['clipping_source']}", wraplength=1050).pack(anchor='w')

    def save():
        path = filedialog.asksaveasfilename(parent=window, title='Save all track candidates',
            initialfile=Path(source).stem+'_moving_tracks.npz', defaultextension='.npz',
            filetypes=[('NumPy archive', '*.npz')])
        if path:
            try:
                save_tracks(path, data, source, fps)
            except Exception as exc:
                messagebox.showerror('Save tracks', str(exc), parent=window)
    ttk.Button(content, text='Save all tracks and stage diagnostics…', command=save).pack(anchor='w', pady=4)
    figure = Figure(figsize=(10.7, 2.4), dpi=100)
    path_ax, err_ax, count_ax = figure.subplots(1, 3)
    pose = data['pose']
    path_ax.plot(pose[:, 0], pose[:, 1], '.-')
    path_ax.plot(0, 0, 'go', label='Frame 1')
    path_ax.set(title='Estimated stage translation', xlabel='X displacement (sensor px)', ylabel='Y displacement (sensor px)')
    path_ax.invert_yaxis()
    pairs = data['pairs']
    x = np.arange(2, len(pairs)+2)
    errors = [p['error'] if p['error'] is not None else np.nan for p in pairs]
    err_ax.plot(x, errors, '.-')
    bad = np.array([not p['supported'] for p in pairs])
    err_ax.scatter(x[bad], np.zeros(bad.sum()), c='red', marker='x', label='Unsupported step')
    err_ax.set(title='Adjacent-frame registration', xlabel='Frame', ylabel='Median match error (px)')
    err_ax.legend(fontsize=8)
    count_ax.plot(x, [p['matches'] for p in pairs], '.-')
    count_ax.axhline(8, color='gray', linestyle='--', label='Minimum 8')
    count_ax.set(title='Stage support', xlabel='Frame', ylabel='Matched strong peaks')
    count_ax.legend(fontsize=8)
    stage_img = plot_image(figure)
    stage = ttk.Label(content, image=stage_img)
    stage.image = stage_img
    stage.pack(anchor='w')

    frame_row = ttk.Frame(content)
    frame_row.pack(fill=tk.X, pady=4)
    ttk.Label(frame_row, text='Tracks').pack(side=tk.LEFT)
    show = tk.StringVar(value='All candidates')
    combo = ttk.Combobox(frame_row, textvariable=show, state='readonly',
                         values=('All candidates', 'Accepted', 'Rejected'), width=18)
    combo.pack(side=tk.LEFT, padx=6)
    columns = ('id', 'detections', 'error', 'motion', 'fixed', 'status')
    holder = ttk.Frame(content)
    holder.pack(fill=tk.X)
    table = ttk.Treeview(holder, columns=columns, show='headings', height=7, selectmode='browse')
    bar = ttk.Scrollbar(holder, command=table.yview)
    table.configure(yscrollcommand=bar.set)
    bar.pack(side=tk.RIGHT, fill=tk.Y)
    table.pack(side=tk.LEFT, fill=tk.X, expand=True)
    for col, label, width in zip(columns, ('ID', 'Detected frames', 'Median error px', 'Moving RMS px', 'Fixed RMS px', 'Selection'), (45, 120, 120, 120, 120, 410)):
        table.heading(col, text=label)
        table.column(col, width=width, stretch=col == 'status')
    current = [None]
    frame_var = tk.DoubleVar(value=0)
    gain = tk.StringVar(value='20')
    controls = ttk.Frame(content)
    controls.pack(fill=tk.X, pady=6)
    ttk.Label(controls, text='Frame').pack(side=tk.LEFT)
    slider = ttk.Scale(controls, from_=0, to=data['count']-1, variable=frame_var)
    slider.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=8)
    ttk.Label(controls, text='Display gain').pack(side=tk.LEFT)
    gains = ttk.Combobox(controls, textvariable=gain, values=('1', '5', '20'), state='readonly', width=4)
    gains.pack(side=tk.LEFT, padx=4)
    detail = tk.StringVar(value='Select a track to inspect original pixels.')
    ttk.Label(content, textvariable=detail, wraplength=1050, justify=tk.LEFT).pack(fill=tk.X)
    row = ttk.Frame(content)
    row.pack(fill=tk.X)
    crop_label = ttk.Label(row)
    crop_label.pack(side=tk.LEFT, anchor='n', padx=(0, 10))
    plots = ttk.Label(row)
    plots.pack(side=tk.LEFT, anchor='n')

    def render(*_):
        j = current[0]
        if j is None:
            return
        fi = max(0, min(data['count']-1, int(round(frame_var.get()))))
        tr = data['tracks'][j]
        center = np.asarray(tr['center'])+data['pose'][fi]
        frame = np.asarray(frame_at(fi))
        # Padded context is display only; extracted apertures must be fully in frame.
        x0, y0 = np.rint(center).astype(int)-32
        patch = np.zeros((64, 64), frame.dtype)
        l, r, t, b = max(0, x0), min(frame.shape[1], x0+64), max(0, y0), min(frame.shape[0], y0+64)
        if r > l and b > t:
            patch[t-y0:b-y0, l-x0:r-x0] = frame[t:b, l:r]
        image = Image.fromarray(np.clip(preview_u8(patch).astype(float)*float(gain.get()), 0, 255).astype('uint8')).convert('RGB')
        half = data['settings']['window']//2
        ImageDraw.Draw(image).rectangle((32-half, 32-half, 32+half-1, 32+half-1), outline='cyan')
        crop = ImageTk.PhotoImage(image.resize((256, 256), Image.Resampling.NEAREST))
        crop_label.configure(image=crop)
        crop_label.image = crop
        error = data['match_errors'][fi, j]
        hit = f'matched, error {error:.2f} px' if np.isfinite(error) else 'not independently detected'
        detail.set(f"Track {tr['id']} · frame {fi+1}/{data['count']} · {hit} · centre ({center[0]:.1f}, {center[1]:.1f})\n"
                   f"Saved pixels at {gain.get()}× display gain; cyan extraction window. "
                   f"Missed-frame positive support {tr['positive_fraction']:.0%}. "
                   + ('Excluded: '+', '.join(tr['reasons']) if tr['reasons'] else 'Accepted (experimental).'))
        channels = data['channels'][:, j]
        xy = intensity_spots.anisotropy(channels)
        radius = np.linalg.norm(xy, axis=1)
        time = np.arange(data['count'])/fps
        fig = Figure(figsize=(7.5, 2.7), dpi=100)
        axes = fig.subplots(1, 3)
        axes[0].plot(xy[:, 0], xy[:, 1], '.', ms=3)
        axes[0].set(title='X/Y · all frames', xlabel='Anisotropy X', ylabel='Anisotropy Y', xlim=(-1.05, 1.05), ylim=(-1.05, 1.05))
        axes[1].plot(time, radius, '.-', ms=3)
        axes[1].set(title='Anisotropy radius', xlabel='Time (s)', ylabel='r')
        axes[2].plot(time, np.mean(channels, axis=1), '.-', ms=3)
        axes[2].set(title='Saved ROI mean', xlabel='Time (s)', ylabel='DN / sensor pixel')
        for ax in axes:
            ax.title.set_fontsize(9)
        for ax in axes[1:]:
            ax.axvline(time[fi], color='gray', linestyle='--')
        plot = plot_image(fig)
        plots.configure(image=plot)
        plots.image = plot

    def selected(_=None):
        selection = table.selection()
        if selection:
            current[0] = int(selection[0])
            render()

    def fill(_=None):
        current[0] = None
        table.delete(*table.get_children())
        for j, tr in enumerate(data['tracks']):
            accepted = not tr['reasons']
            if show.get() == 'Accepted' and not accepted or show.get() == 'Rejected' and accepted:
                continue
            fmt = lambda v: f'{v:.2f}' if v is not None else '—'
            table.insert('', 'end', iid=str(j), values=(tr['id'], f"{tr['detections']}/{data['count']}", fmt(tr['error']),
                fmt(tr['moving_rms']), fmt(tr['fixed_rms']), ', '.join(tr['reasons']) or 'Accepted'))
        children = table.get_children()
        if children:
            table.selection_set(children[0])
            selected()
        else:
            detail.set('No tracks in this selection.')
            crop_label.configure(image='')
            plots.configure(image='')
    table.bind('<<TreeviewSelect>>', selected)
    combo.bind('<<ComboboxSelected>>', fill)
    gains.bind('<<ComboboxSelected>>', render)
    slider.configure(command=render)
    fill()
    return window
