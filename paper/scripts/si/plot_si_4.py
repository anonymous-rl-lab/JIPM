"""Plot fixed external scores; no fitting, resampling, or seed selection."""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
R=Path(__file__).resolve().parent
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'axes.titlesize':10,'axes.labelsize':9,'xtick.labelsize':8,'ytick.labelsize':9,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42,'ps.fonttype':42,'savefig.facecolor':'white'})
C=pd.read_csv(R/'evidence/external/costanzo/results/method_summary.csv').set_index('method')
J=pd.read_csv(R/'evidence/external/jonikas/results/method_summary.csv').set_index('method')
names=['PaD','RBF SVM','XGBoost','CatBoost']
keys=[['PD_frozen'],['svm_17'],['xgboost_17','xgboost_29','xgboost_43'],['catboost_17','catboost_29','catboost_43']]
fig,axs=plt.subplots(1,2,figsize=(8.0,2.2))
for ax,df,metric,title in zip(axs,[C,J],['correct','auroc'],['a  Costanzo: response orientation','b  Jonikas: reference ranking']):
 for y,ks in enumerate(keys):
  ks=[k for k in ks if k in df.index];v=df.loc[ks,metric].to_numpy(float)
  col='black' if y==0 else '.38'
  ax.hlines(y,v.min(),v.max(),color=col,lw=1.4,zorder=2)
  if len(v)>1:ax.scatter(v[1:],np.full(len(v)-1,y),s=30,facecolor='white',edgecolor=col,zorder=3,lw=1)
  ax.scatter(v[0],y,s=40 if y==0 else 25,color=col,zorder=4)
  if v.max()>v.min():
   label=f'{v.min():.0f}-{v.max():.0f}' if metric=='correct' else f'{v.min():.3f}-{v.max():.3f}'
  else:
   label=f'{v[0]:.0f}' if metric=='correct' else f'{v[0]:.3f}'
  dx=.32 if metric=='correct' else .006
  ax.text(v.max()+dx,y,label,va='center',fontsize=9,weight='bold' if y==0 else 'normal',color=col)
 ax.set_yticks(range(4),names);ax.set_ylim(3.5,-.65)
 ax.set_title(title,loc='left',weight='bold',pad=9)
 ax.grid(axis='x',color='.91',lw=.55);ax.set_axisbelow(True)
 if metric=='correct':ax.set(xlim=(599,613),xlabel='Correct orientations / 657');ax.set_xticks([600,605,610])
 else:ax.set(xlim=(.635,.925),xlabel='AUROC');ax.set_xticks([.65,.75,.85])
fig.subplots_adjust(left=.11,right=.985,bottom=.26,top=.8,wspace=.42)
# The paper relabelled the historical model after plotting, keeping both
# y-axis labels flush right and preserving the original panel geometry.
import pymupdf
from matplotlib import font_manager
import tempfile

target = R / 'figures/figure3_external.pdf'
with tempfile.TemporaryDirectory() as temp:
    historical = Path(temp) / 'external.pdf'
    fig.savefig(historical, bbox_inches='tight')
    plt.close(fig)
    with pymupdf.open(historical) as doc:
        page = doc[0]
        labels = [s for block in page.get_text('dict')['blocks']
                  for line in block.get('lines', []) for s in line['spans']
                  if s['text'] == 'PaD']
        if len(labels) != 2:
            raise ValueError('Expected one historical method label in each panel')
        for span in labels:
            page.add_redact_annot(pymupdf.Rect(span['bbox']), fill=False)
        page.apply_redactions(images=0, graphics=0)
        font_path = font_manager.findfont('DejaVu Sans')
        font = pymupdf.Font(fontfile=font_path)
        for span in labels:
            right_edge = span['bbox'][2]
            x = right_edge - font.text_length('JIPM', fontsize=span['size'])
            page.insert_text((x, span['origin'][1]), 'JIPM', fontname='JIPMSans',
                             fontfile=font_path, fontsize=span['size'], color=(0,0,0))
        doc.subset_fonts()
        doc.save(target, garbage=4, deflate=True)
