"""Reproduce the R85/R87 pupil masks used in the signal-processing guide.

Run from any directory: python codex/work/signal_processing_guide/build_masks.py
Dependencies: numpy, scipy, pillow, matplotlib.

Outputs are 1000 x 1000 TIFFs. For *_hole_blocked.tif, 255 means blocked
by the hole, 0 means not blocked BY THE HOLE. The finite outer pupil is separate.
For *_pupil_transmission.tif, 255 means collected and 0 means excluded.
Both arrays use [row=y down, column=x right]; pupil centre=(500,500), radius=350.
NA_out=1.3; calibration to the physical analyser axes is still required.

R87 follows the supplied fig-annulus-errors-full.py mapping, including its
unusual source indexing mask[x_index,y_index]. R85 is derived from Hugh's
cleaned binary PNG, not a newly measured pupil. No physical mm scale is
asserted for R85. The TIFF extension changes storage, not calibration quality.
"""
from pathlib import Path
import json, hashlib
import numpy as np
from PIL import Image
from scipy import ndimage
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, Patch
from matplotlib.lines import Line2D

HERE=Path(__file__).resolve().parent
SOURCES=HERE/'sources'
N=1000; CENTRE=500; RADIUS=350; NA_OUT=1.3
xx,yy=np.meshgrid(np.arange(N),np.arange(N))
pupil=(xx-CENTRE)**2+(yy-CENTRE)**2<=RADIUS**2

def sample_nearest(image, rows, cols):
    ri=np.rint(rows).astype(int); ci=np.rint(cols).astype(int)
    ok=(ri>=0)&(ri<image.shape[0])&(ci>=0)&(ci<image.shape[1])
    return np.where(ok,image[np.clip(ri,0,image.shape[0]-1),np.clip(ci,0,image.shape[1]-1)],0)

def mask_stats(mask, pixel_na=NA_OUT/RADIUS):
    y,x=np.nonzero(mask)
    return {'area_pixels':int(mask.sum()),'area_equivalent_na':float(np.sqrt(mask.sum()/np.pi)*pixel_na),
            'width_na':float((x.max()-x.min()+1)*pixel_na),
            'height_na':float((y.max()-y.min()+1)*pixel_na),
            'centre_of_area_na_xy':[float((x.mean()-CENTRE)*pixel_na),float((CENTRE-y.mean())*pixel_na)],
            'fraction_of_outer_pupil':float(mask.sum()/pupil.sum())}

def main():
    # R85: identify the bounded dark hole inside the binary bright pupil.
    image85=np.asarray(Image.open(SOURCES/'r85_cleaned_circle_with_hole.png').convert('L'))>127
    ys,xs=np.nonzero(image85)
    cx=(xs.min()+xs.max())/2; cy=(ys.min()+ys.max())/2
    outer=((xs.max()-xs.min())+(ys.max()-ys.min()))/4
    bounded_hole=ndimage.binary_fill_holes(image85)&~image85
    components,ncomp=ndimage.label(bounded_hole)
    areas=np.bincount(components.ravel()); areas[0]=0
    main_component=int(areas.argmax())
    discarded=int(areas.sum()-areas[main_component])
    assert discarded<100, 'Inspect source: substantial additional blocked regions.'
    bounded_hole=components==main_component
    hole85=sample_nearest(bounded_hole,cy+(yy-CENTRE)*outer/RADIUS,cx+(xx-CENTRE)*outer/RADIUS)>0

    # R87: exact source pixel mapping used by the supplied figure generator.
    image87=np.asarray(Image.open(SOURCES/'r87_image_mirror_binary.tif'))
    ratio=(2.4/RADIUS)/(1.4/235)
    hole87=sample_nearest(image87,217+(xx-CENTRE)*ratio,230+(yy-CENTRE)*ratio)!=0
    assert np.array_equal(hole87&~pupil,np.zeros_like(pupil)), 'Hole extends outside pupil.'
    # Native source size/scale check, independently of common-grid resampling.
    native_eq=np.sqrt(np.count_nonzero(image87)/np.pi)*(1.4/235)/2.4*NA_OUT

    old_file=SOURCES/'r87_old_published_panel.png'
    old=np.asarray(Image.open(old_file).convert('RGB'))[28:248,64:283]
    purple=(old[:,:,0]>40)&(old[:,:,0]<95)&(old[:,:,1]<45)&(old[:,:,2]>55)
    lab,_=ndimage.label(purple); old_hole=lab==lab[109,106]
    # Reproduce the former guide illustration as a diagnostic, NOT a mask source.
    old_cx,old_cy,old_outer=109.,109.5,109.25
    old_na=np.sqrt(old_hole.sum()/np.pi)*NA_OUT/old_outer
    old_on_grid=sample_nearest(old_hole,old_cy+(yy-CENTRE)*old_outer/RADIUS,old_cx+(xx-CENTRE)*old_outer/RADIUS)>0

    qx=(xx-CENTRE)*NA_OUT/RADIUS; qy=(CENTRE-yy)*NA_OUT/RADIUS
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.titlesize':11})
    fig,axes=plt.subplots(1,2,figsize=(7.5,3.8),layout='constrained')
    for ax,hole,nom,title in [(axes[0],hole85,.39,'R85 Polarcam\nFrom Hugh’s cleaned PNG'),
                             (axes[1],hole87,.38,'R87 separate APD setup\nFrom the source TIFF and mapping')]:
        ax.add_patch(Circle((0,0),NA_OUT,facecolor='#dce9ed',edgecolor='black',lw=.8))
        ax.contourf(qx,qy,hole.astype(float),levels=[.5,1.5],colors=['#555555'])
        ax.add_patch(Circle((0,0),nom,fill=False,color='#bd582b',ls='--',lw=1.3))
        ax.set(xlim=(-1.45,1.45),ylim=(-1.45,1.45),aspect='equal',xlabel='BFP x (NA units)',ylabel='BFP y (NA units)',title=title)
        ax.set_xticks([-1,0,1]); ax.set_yticks([-1,0,1]); ax.spines[['top','right']].set_visible(False)
    fig.legend(handles=[Patch(facecolor='#dce9ed',label='Collected pupil'),Patch(facecolor='#555555',label='Excluded hole'),Line2D([0],[0],color='#bd582b',ls='--',label='Nominal circular hole')],loc='outside lower center',ncol=3,frameon=False,fontsize=9)
    fig.savefig(HERE/'pupil_masks.png',dpi=300); plt.close(fig)

    fig,ax=plt.subplots(figsize=(5.6,5.0),layout='constrained')
    ax.contourf(qx,qy,hole87.astype(float),levels=[.5,1.5],colors=['#dce9ed'])
    ax.contour(qx,qy,hole87.astype(float),levels=[.5],colors=['#176b85'],linewidths=1.5)
    ax.contour(qx,qy,old_on_grid.astype(float),levels=[.5],colors=['#c26432'],linewidths=1.5)
    ax.add_patch(Circle((0,0),.38,fill=False,color='0.35',ls='--',lw=1))
    ax.set(xlim=(-.6,.6),ylim=(-.6,.6),aspect='equal',xlabel='BFP x (NA units)',ylabel='BFP y (NA units)',title='R87 hole: source mapping versus former illustration')
    ax.legend(handles=[Line2D([0],[0],color='#176b85',label=f'Source TIFF: area-equivalent NA {mask_stats(hole87)["area_equivalent_na"]:.3f}'),
                       Line2D([0],[0],color='#c26432',label=f'Former guide illustration: NA {old_na:.3f}'),
                       Line2D([0],[0],color='0.35',ls='--',label='Nominal circle: NA 0.38')],loc='upper right',fontsize=8.5)
    fig.savefig(HERE/'r87_size_comparison.png',dpi=250); plt.close(fig)

    contours={}
    for name,hole in [('r85',hole85),('r87',hole87)]:
        blocked=(hole.astype('uint8')*255)
        transmitted=((pupil&~hole).astype('uint8')*255)
        for suffix,array in [('hole_blocked',blocked),('pupil_transmission',transmitted)]:
            target=HERE/f'{name}_{suffix}.tif'
            Image.fromarray(array).save(target,compression='tiff_lzw')
            assert np.array_equal(np.asarray(Image.open(target)),array)
        # Compact vector outlines for a standalone LaTeX file, no image dependency.
        f,a=plt.subplots(); c=a.contour(qx,qy,hole.astype(float),levels=[.5])
        contour=max(c.allsegs[0],key=len)[::3]
        contours[name]=contour.tolist(); plt.close(f)

    metadata={
        'grid':{'shape':[N,N],'array_order':'row y down, column x right','centre_xy':[CENTRE,CENTRE],
                'outer_radius_px':RADIUS,'outer_na':NA_OUT,'value_255':'blocked in hole_blocked; transmitted in pupil_transmission'},
        'r85':{'source_file':'sources/r85_cleaned_circle_with_hole.png','source_centre_xy':[cx,cy],'source_outer_radius_px':outer,
               'source_provenance':'Hugh-Bowman/Dipole_through_bfp_jagged_hole_optics_simulation commit fbe474b2c3976b09f78c13e7a07ddcce5c78ca80',
               'discarded_isolated_source_pixels':discarded,
               'physical_mm_scale':None,'status':'derived from cleaned image, not new acquisition; analyser registration unverified',**mask_stats(hole85)},
        'r87':{'source':'sources/r87_image_mirror_binary.tif','source_array_index_centre':[217,230],
               'source_mm_per_px':1.4/235,'outer_pupil_radius_mm':2.4,
               'mapping':'source[round(217+dx*ratio), round(230+dy*ratio)], ratio=(2.4/350)/(1.4/235)',
               'native_area_equivalent_na':float(native_eq),'status':'reproduces supplied historical mapping; current hardware not remeasured',**mask_stats(hole87)},
        'old_illustration':{'area_equivalent_na':float(old_na),'mistaken_outer_radius_px':old_outer,
                            'problem':'Pupil-edge selection included the rounded panel border; the resulting scale was too small.'},
        'source_sha256':{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in SOURCES.iterdir() if p.is_file()},
        'vector_outlines_na':contours}
    (HERE/'mask_metadata.json').write_text(json.dumps(metadata,indent=2),encoding='utf-8')
    print(json.dumps({k:v for k,v in metadata.items() if k not in ['vector_outlines_na','source_sha256']},indent=2))

if __name__=='__main__': main()
