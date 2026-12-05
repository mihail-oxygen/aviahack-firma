"""Render a local PNG of terrain-aware synthetic coverage, no external map tiles."""
import gzip
import json
from pathlib import Path
import sys
from .synthetic import ROOT, load_scene, terrain_height
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from shapely.geometry import mapping


def preview(height_agl_m=100):
    cfg, boundary, district, forward, inverse = load_scene('config/connectivity_demo.json')
    out = ROOT / cfg['outputs']['directory']
    manifest = json.loads((out / 'manifest.json').read_text(encoding='utf-8'))
    step = cfg['grid']['step_m']
    xmin, ymin, xmax, ymax = district.bounds
    imin, imax = int(np.floor(xmin / step)), int(np.ceil(xmax / step))
    jmin, jmax = int(np.floor(ymin / step)), int(np.ceil(ymax / step))
    w, h = imax - imin, jmax - jmin
    gx, gy = np.meshgrid((np.arange(imin, imax) + .5) * step, (np.arange(jmax - 1, jmin - 1, -1) + .5) * step)
    z = terrain_height(gx, gy, cfg['propagation']['terrain_seed_phase'])
    dz_y, dz_x = np.gradient(z, step, step)
    shade = np.clip(.75 - 1.5 * dz_x + 1.5 * dz_y, .3, 1)
    base = np.stack([shade * 225, shade * 230, shade * 225], axis=-1).astype('uint8')
    status_raster = np.full((h, w), -1, dtype=int)
    codes = {'available': 0, 'degraded': 1, 'unavailable': 2}
    with gzip.open(out / cfg['outputs']['coverage'], 'rt', encoding='utf-8') as f:
        for line in f:
            p = json.loads(line)['properties']
            layer = next(v for v in p['layers'] if v['height_agl_m'] == height_agl_m)
            status_raster[jmax - 1 - p['grid_j'], p['grid_i'] - imin] = codes[layer['link_status']]
    palette = np.array([[28, 155, 110], [240, 171, 53], [91, 102, 122]])
    for code in range(3):
        mask = status_raster == code
        base[mask] = (.70 * palette[code] + .30 * base[mask]).astype('uint8')
    base[status_raster == -1] = [246, 248, 250]
    scale = 3
    img = Image.fromarray(base).resize((w * scale, h * scale), Image.Resampling.NEAREST)
    canvas = Image.new('RGB', (w * scale + 80, h * scale + 170), '#f6f8fa')
    canvas.paste(img, (40, 100))
    draw = ImageDraw.Draw(canvas)
    font_path = Path('C:/Windows/Fonts/arial.ttf')
    font = ImageFont.truetype(str(font_path), 23)
    small = ImageFont.truetype(str(font_path), 17)
    draw.text((40, 15), 'Кобяйский район — синтетическое покрытие', fill='#172c3c', font=font)
    draw.text((40, 48), f'{height_agl_m} м над синтетическим рельефом · ячейка 1 км · станции и связь условные', fill='#31465a', font=small)
    sites = json.loads((out / cfg['outputs']['stations']).read_text())['features']
    for site in sites:
        p = site['properties']
        x = 40 + (p['x_m'] / step - imin) * scale
        y = 100 + (jmax - p['y_m'] / step) * scale
        draw.ellipse((x - 3, y - 3, x + 3, y + 3), fill='#ffffff', outline='#112947', width=1)
    y = canvas.height - 46
    hi = cfg['grid']['heights_agl_m'].index(height_agl_m)
    fractions = manifest['area_fractions_by_height'][hi]
    for x, label, key, color in [(40, 'Связь', 'available', '#1c9b6e'),
                                (340, 'Ухудшение', 'degraded', '#f0ab35'),
                                (700, 'Нет связи', 'unavailable', '#5b667a')]:
        draw.rectangle((x, y, x + 18, y + 18), fill=color)
        draw.text((x + 27, y - 1), f'{label}: {fractions[key]:.1%} площади', fill='#172c3c', font=small)
    path = out / f'preview_{height_agl_m}m.png'
    canvas.save(path)
    print(path)
    return path


if __name__ == '__main__':
    preview()
