"""Read the supplied oxView snapshot and draw a first map of its DNA parts.

This is a structural illustration, not a dynamics simulation or an APD fit.
Run with the Polarcam Python environment. Outputs stay beside this file.
"""
from pathlib import Path
from collections import Counter
from itertools import groupby
import hashlib
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[2]
SOURCE = ROOT / 'pHinge_128.oxview'
data = json.loads(SOURCE.read_text(encoding='utf-8'))
strands = data['systems'][0]['strands']
monomers = {m['id']: m for s in strands for m in s['monomers']}
scaffold = max(strands, key=lambda s: len(s['monomers']))
test_staples = [s for s in strands if s is not scaffold and
                {m.get('cluster') for m in s['monomers']} == {3}]
test_scaffold = [m for m in scaffold['monomers'] if m['cluster'] == 3]
test_paired = [m for m in test_scaffold if 'bp' in m]
test_unpaired = [m for m in test_scaffold if 'bp' not in m]
pivot_runs = [list(g) for c, g in groupby(scaffold['monomers'],
                                       key=lambda m: m['cluster']) if c == 4]
# Check that the file's grouping supports the labels used in this illustration.
assert len(test_paired) == 128
assert len(test_unpaired) == 8 and all(m['type'] == 'T' for m in test_unpaired)
assert len(test_staples) == 8 and all(len(s['monomers']) == 16 for s in test_staples)
assert len(pivot_runs) == 7
assert all('bp' not in m for r in pivot_runs for m in r)
assert all(monomers[m['bp']]['bp'] == m['id'] for m in monomers.values() if 'bp' in m)

scale = 0.8518  # nm per oxDNA unit, official oxView file-format documentation
pts = {i: np.array(m['p']) * scale for i, m in monomers.items()}
centres = {c: np.mean([pts[i] for i, m in monomers.items() if m['cluster'] == c], axis=0)
           for c in [1, 2, 3, 4]}
origin = centres[4]
x = centres[1] - origin
x /= np.linalg.norm(x)
y = centres[2] - origin
y -= np.dot(y, x) * x
y /= np.linalg.norm(y)
project = lambda p: np.array([np.dot(p-origin, x), np.dot(p-origin, y)])
xy = {i: project(p) for i, p in pts.items()}
colours = {1: '#2077aa', 2: '#168777', 3: '#d37b12', 4: '#8b4b9b'}
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 11})
fig, axes = plt.subplots(1, 2, figsize=(13.5, 6.4), gridspec_kw={'width_ratios': [1.2, 1]})
ax, detail = axes
for c in [1, 2, 4, 3]:
    edges = []
    for i, m in monomers.items():
        j = m.get('n3')
        if m['cluster'] == c and j in monomers:
            edges.append([xy[i], xy[j]])
    ax.add_collection(LineCollection(edges, colors=colours[c], linewidths=.7, alpha=.8))
    ids = [i for i, m in monomers.items() if m['cluster'] == c]
    p = np.array([xy[i] for i in ids])
    ax.scatter(p[:, 0], p[:, 1], s=1.4, color=colours[c], alpha=.65)
ax.autoscale()
ax.margins(.17)
ax.set_ylim(-20, 65)
ax.set_aspect('equal')
ax.set_xlabel('Position in the chosen viewing plane (nm)')
ax.set_ylabel('Position in the chosen viewing plane (nm)')
ax.set_title('A  The supplied DNA model', loc='left', weight='bold', pad=15)
for c, label, offset in [(1, 'Arm A\nDNA bundle', (20, -34)),
                          (2, 'Arm B\nDNA bundle', (-85, 35)),
                          (3, 'Test segment\n128 base pairs', (15, 10)),
                          (4, 'Pivot\n7 unpaired scaffold links', (-5, -60))]:
    ax.annotate(label, project(centres[c]), xytext=offset, textcoords='offset points',
                color=colours[c], weight='bold', fontsize=11,
                arrowprops={'arrowstyle': '-', 'color': colours[c]},
                bbox={'facecolor':'white','edgecolor':'none','alpha':.9,'pad':2})
ax.spines[['top', 'right']].set_visible(False)

detail.set_title('B  What makes up the test segment?', loc='left', weight='bold', pad=15)
detail.set_xlim(-1, 137)
detail.set_ylim(-5, 6)
detail.axis('off')
detail.text(0, 5.1, 'One continuous part of the long scaffold', fontsize=12, weight='bold')
detail.plot([0, 4], [3.8, 3.8], color='#8b4b9b', lw=4)
detail.plot([4, 132], [3.8, 3.8], color=colours[3], lw=4)
detail.plot([132, 136], [3.8, 3.8], color='#8b4b9b', lw=4)
for i in range(8):
    a = 4 + 16*i
    detail.plot([a+.8, a+15.2], [2.5, 2.5], color='#444444', lw=4, solid_capstyle='butt')
    detail.text(a+8, 1.8, '16', ha='center', fontsize=9)
    for z in np.linspace(a+2, a+14, 4):
        detail.plot([z,z], [2.65,3.65], color='#b2b8bf', lw=.8)
detail.text(68, .8, '8 separate complementary strands (16 bases each)', ha='center', fontsize=11)
detail.text(0,-.35,'Gaps between bars mark nicks, not missing bases',fontsize=10)
detail.text(0,-1.4,'4 unpaired T bases at each end of the test segment',fontsize=10,color='#8b4b9b')
detail.text(0,-2.65,'Base-paired describes which bases are joined across\nthe duplex. Nicked describes continuity along a backbone.',
            fontsize=11, linespacing=1.5)
detail.text(0,-4.35,'This is the topology in this file; the experimental\nsample may have been prepared differently.',fontsize=10,color='#555',linespacing=1.4)
fig.suptitle('pHinge_128: two arms, a flexible pivot, and a test segment', fontsize=17, weight='bold')
fig.text(.5,.025,'Model coordinates projected into an arm-defined plane. Gold nanorod and coverslip are not included.\nOne saved configuration does not determine the equilibrium angle or its range of motion.',ha='center',fontsize=10,color='#555')
fig.subplots_adjust(top=.83,bottom=.16,wspace=.32,left=.07,right=.97)
fig.savefig(OUT/'structure_map.png', dpi=190, facecolor='white')
fig.savefig(OUT/'structure_map.svg', facecolor='white')

summary = {'source':str(SOURCE), 'sha256':hashlib.sha256(SOURCE.read_bytes()).hexdigest(),
           'source_date':data.get('date'), 'strand_count':len(strands),
           'scaffold_nt':len(scaffold['monomers']), 'short_strand_count':len(strands)-1,
           'nucleotides':len(monomers), 'test_bp':len(test_paired),
           'test_complements_nt':[len(s['monomers']) for s in test_staples],
           'test_unpaired_T':len(test_unpaired), 'pivot_links_nt':[len(r) for r in pivot_runs],
           'cluster_roles':{'1':'arm A','2':'arm B','3':'test segment + 4T ends','4':'pivot links'},
           'scope':'One structural snapshot; no simulation, motion prediction, or APD reanalysis.'}
(OUT/'model_inventory.json').write_text(json.dumps(summary,indent=2)+'\n',encoding='utf-8')
print(json.dumps(summary,indent=2))
