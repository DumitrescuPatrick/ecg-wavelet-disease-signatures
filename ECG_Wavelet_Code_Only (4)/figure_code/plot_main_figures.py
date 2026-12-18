"""Render the two main figures exclusively from included aggregate CSVs."""
from pathlib import Path
import argparse,csv,json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

def number(x):
 x=float(x)
 for p in [4,6,8,10]:
  if x==0 or round(x,p)!=0:return f'{x:+.{p}f}'
 return f'{x:+.12f}'
def rows(p):
 with Path(p).open() as f:return list(csv.DictReader(f))
def render(data,output):
 data=Path(data);output=Path(output);output.mkdir(parents=True,exist_ok=True)
 plt.rcParams.update({'font.family':'sans-serif','font.sans-serif':['Arial','Helvetica','DejaVu Sans'],'font.size':10,'axes.labelsize':10,'axes.linewidth':.7,'pdf.fonttype':42,'ps.fonttype':42,'svg.fonttype':'none','savefig.facecolor':'white'})
 def save(fig,name):
  for ext in ['pdf','svg']:fig.savefig(output/(name+'.'+ext),facecolor='white')
  fig.savefig(output/(name+'.png'),dpi=1000,facecolor='white')
  p=output/(name+'.png')
  with Image.open(p) as im:im.convert('RGB').save(p,dpi=(1000,1000))
  with Image.open(p) as im:im.save(output/(name+'.tiff'),compression='tiff_lzw',dpi=(1000,1000))
  plt.close(fig)
 def axes(fig,spec,records):
  sub=spec.subgridspec(1,2,width_ratios=[1.65,1.1],wspace=.05);ax=fig.add_subplot(sub[0]);tab=fig.add_subplot(sub[1],sharey=ax);n=len(records);ys=np.arange(n)[::-1]
  ax.axvline(0,color='.4',ls='--',lw=.8);ax.set_xlim(-.045,.092);ax.set_ylim(-.65,n-.35)
  ax.spines[['top','right','left']].set_visible(False);ax.tick_params(axis='y',length=0);ax.set_yticks(ys,[r['label']for r in records]);ax.set_xticks([-.04,-.02,0,.02,.04,.06,.08]);ax.set_xlabel('Paired ΔAUROC')
  tab.axis('off');tab.set_xlim(0,1);tab.text(.02,n-.02,'ΔAUROC (95% CI)',va='bottom',fontsize=9)
  for y,r in zip(ys,records):
   d,l,h=[float(r[k])for k in ['delta','CI95_lower','CI95_upper']];marker=r.get('marker','s');color=r.get('color','#333333');ax.errorbar(d,y,xerr=[[d-l],[h-d]],fmt=marker,color=color,mfc='white'if marker=='D'else color,mec=color,ms=5,capsize=2.5,lw=1.0,mew=.9)
   tab.text(.02,y,f'{number(d)} ({number(l)}, {number(h)})',va='center',fontsize=9)
  return ax
 primary=rows(data/'figure_1_primary.csv');fig=plt.figure(figsize=(7.48,4.1));fig.subplots_adjust(left=.25,right=.99,bottom=.16,top=.88);axes(fig,fig.add_gridspec(1,1)[0],primary);save(fig,'Figure_1_primary')
 af=rows(data/'figure_2_af_comparators.csv');fig=plt.figure(figsize=(7.48,4.65));fig.subplots_adjust(left=.27,right=.99,bottom=.12,top=.89,hspace=.78);gs=fig.add_gridspec(2,1)
 for k,(panel,title)in enumerate([('A','Waveform-only comparisons'),('B','Measurement comparators')]):
  rr=[r for r in af if r['panel']==panel];ax=axes(fig,gs[k],rr);ax.text(-.59,1.26,panel,transform=ax.transAxes,fontweight='bold',fontsize=11);ax.text(-.46,1.26,title,transform=ax.transAxes,fontsize=10)
  if k==0:ax.set_xlabel('')
 save(fig,'Figure_2_AF_comparators')
 (output/'plotted_data.json').write_text(json.dumps({'figure_1':primary,'figure_2':af,'direction':'expanded minus baseline; rows are separate paired comparisons'},indent=2)+'\n')
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--data',type=Path,default=Path('aggregates'));p.add_argument('--output',type=Path,default=Path('generated_figures'));a=p.parse_args();render(a.data,a.output)
