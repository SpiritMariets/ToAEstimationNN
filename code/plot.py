"""Графики метрик по SNR из JSON оценки и рисунки статьи из её данных."""
import argparse
import csv
import glob
import json
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyBboxPatch, FancyArrowPatch

LABELS = {'transformer': 'Transformer', 'transformer_snr_oracle': 'Transformer + известный SNR',
          'transformer_snr_estimated': 'Transformer + оценённый SNR'}


def paper_figures(root, output):
 ROOT, OUT = root, output
 OUT.mkdir(parents=True, exist_ok=True)
 plt.rcParams.update({'font.family':'Liberation Serif','font.size':10,'axes.spines.top':False,
                      'axes.spines.right':False,'axes.grid':True,'grid.alpha':.2,
                      'pdf.fonttype':42,'savefig.bbox':'tight'})
 rows=list(csv.DictReader((ROOT/'data/esprit_grid.csv').open()))
 summary = {}
 for m in sorted({int(row['m']) for row in rows}):
  d = [row for row in rows if int(row['m']) == m]
  summary[str(m)] = dict(ms=float(np.mean([float(r['inference_ms_mean']) for r in d])),
                        f1_percent=100 * float(np.mean([float(r['f1']) for r in d])))

 def save(fig,name):
  fig.savefig(OUT/(name+'.pdf'));fig.savefig(OUT/(name+'.png'),dpi=180);plt.close(fig)

 fig,ax=plt.subplots(figsize=(4.5,4.0))
 R=3.;angles=np.arange(6)*np.pi/3;bs=R*np.c_[np.cos(angles),np.sin(angles)]
 rng=np.random.default_rng(42);r=R*np.sqrt(rng.random(200));a=2*np.pi*rng.random(200)
 ax.scatter(r*np.cos(a),r*np.sin(a),s=7,c='#7a8fa5',alpha=.45,label='Условные точки приёмников')
 ax.add_patch(Circle((0,0),R,fill=False,color='#384b5c',lw=1.3))
 ax.plot(np.r_[bs[:,0],bs[0,0]],np.r_[bs[:,1],bs[0,1]],'--',color='#8c9aa4',lw=1)
 ax.scatter(bs[:,0],bs[:,1],marker='^',s=75,color='#b24b39',label='Базовые станции',zorder=4)
 for i,(x,y) in enumerate(bs):ax.annotate(f'БС {i+1}',(x,y),xytext=(5,6),textcoords='offset points',fontsize=9)
 ax.annotate('',(R,0),(0,0),arrowprops={'arrowstyle':'<->','lw':1.2,'color':'#233c55'})
 ax.text(1.05,.14,'R = 3 км',color='#233c55');ax.set(xlim=(-3.5,3.8),ylim=(-3.5,3.5),xlabel='x, км',ylabel='y, км',aspect='equal')
 ax.legend(loc='lower center',bbox_to_anchor=(.5,-.29),frameon=False,fontsize=9)
 save(fig,'geometry')

 fig,axs=plt.subplots(1,2,figsize=(7.1,2.65),layout='constrained')
 colors=['#a3a9ae','#6e91b0','#44735f','#af563d']
 for m,c in zip([128,200,400,512],colors):
  d=[x for x in rows if int(x['m'])==m];s=[int(x['snr_db']) for x in d]
  axs[0].plot(s,[float(x['ospa_mean_ns']) for x in d],'-o',ms=3,color=c,label=f'm={m}')
  axs[1].plot(s,[float(x['f1'])*100 for x in d],'-o',ms=3,color=c,label=f'm={m}')
 axs[0].set(xlabel='SNR, дБ',ylabel='OSPA, нс',xticks=range(0,31,5))
 axs[1].set(xlabel='SNR, дБ',ylabel='F1, %',xticks=range(0,31,5),ylim=(0,50))
 axs[0].legend(frameon=False,fontsize=9,loc='lower left');save(fig,'esprit_snr')

 fig,ax=plt.subplots(figsize=(5.4,2.7),layout='constrained')
 ms=[32,64,128,200,400,512];x=[summary[str(m)]['ms'] for m in ms];y=[summary[str(m)]['f1_percent'] for m in ms]
 ax.plot(x,y,color='#647888',lw=1)
 ax.scatter(x,y,c=np.arange(6),cmap='viridis',s=40,zorder=3)
 for m,xx,yy in zip(ms,x,y):
  offset=(-27,-12) if m==512 else (5,4)
  ax.annotate(str(m),(xx,yy),xytext=offset,textcoords='offset points',fontsize=9)
 ax.set(xlabel='Среднее время на канал, мс',ylabel='Среднее по SNR значение F1, %',xlim=(0,100),ylim=(5,38))
 save(fig,'tradeoff')

 fig,ax=plt.subplots(figsize=(7.1,3.25));ax.set_axis_off();ax.set_xlim(0,10);ax.set_ylim(0,4.6)
 def box(x,y,w,h,t,color='#edf1f4',fs=9):
  p=FancyBboxPatch((x,y),w,h,boxstyle='round,pad=0.05,rounding_size=0.06',facecolor=color,edgecolor='#5e7180',lw=.8)
  ax.add_patch(p);ax.text(x+w/2,y+h/2,t,ha='center',va='center',fontsize=fs);return p
 def arrow(a,b):ax.add_patch(FancyArrowPatch(a,b,arrowstyle='-|>',mutation_scale=10,color='#536a7c',lw=1.0))
 box(.15,.55,1.15,.85,'Готовый CIR\nRe / Im')
 box(1.9,.55,1.45,.85,'Проекция +\nпозиция')
 box(4.0,.55,.65,.85,'+',color='#e3ece5',fs=15)
 box(5.3,.55,1.4,.85,'Кодировщик\nTransformer')
 box(7.25,.55,1.45,.85,'Декодер\nTransformer')
 box(9.1,.55,.7,.85,'τ₁, …\nEOS',fs=9)
 arrow((1.3,.975),(1.85,.975));arrow((3.35,.975),(3.95,.975));arrow((4.65,.975),(5.25,.975));arrow((6.7,.975),(7.2,.975));arrow((8.7,.975),(9.05,.975))
 box(.15,2.8,2.45,.8,'CNN: оценка SNR\nодин скаляр, дБ',color='#f4ece2')
 box(3.35,2.8,2.0,.8,'MLP-эмбеддинг\nSNR',color='#e3ece5')
 arrow((.72,1.4),(.72,2.75));arrow((2.6,3.2),(3.3,3.2));arrow((4.325,2.8),(4.325,1.45))
 ax.text(3.45,3.95,'Внешний SNR либо выход CNN',fontsize=9)
 arrow((4.3,3.8),(4.3,3.63))
 ax.text(5.6,2.2,'Без SNR: ветвь условия пропускается',fontsize=9,color='#536a7c')
 ax.text(7.1,.12,'Предыдущие задержки / SOS',fontsize=9)
 arrow((8.,.3),(8.,.5))
 save(fig,'architecture')


def report_snr(report, path):
    requested = report['configuration'].get('requested_snr_range_db')
    if requested is not None:
        lo, hi = requested
        if not np.isclose(lo, hi, rtol=0, atol=1e-6):
            raise ValueError(f'{path}: для кривой по SNR требуется фиксированный SNR, не диапазон')
        snr = float(lo)
    else:
        labels = [r.get('noise_level_db') for r in report['samples']]
        if not labels or any(x is None for x in labels) or not np.isfinite(labels).all():
            raise ValueError(f'{path}: отсутствует фиксированный SNR')
        snr = float(labels[0])
        if not np.allclose(labels, snr, rtol=0, atol=1e-6):
            raise ValueError(f'{path}: отчёт содержит несколько уровней SNR')
    if not np.isfinite(snr):
        raise ValueError(f'{path}: неконечный SNR')
    return snr


def result_figures(paths, output):
    records, unique, protocol = [], set(), None
    protocol_keys = ('bandwidth_hz', 'carriers', 'tolerance_ns', 'cutoff_ns', 'ospa_order')
    for path in paths:
        report = json.loads(path.read_text())
        if report.get('schema_version') != 2 or 'methods' not in report:
            raise ValueError(f'{path}: нужен JSON из evaluate.py')
        cfg = report['configuration']
        current = {key: cfg[key] for key in protocol_keys}
        if protocol is None:
            protocol = current
        elif current != protocol:
            raise ValueError('отчёты используют разные полосы, сетки или определения метрик')
        snr = report_snr(report, path)
        for method, metrics in report['methods'].items():
            name = f"ESPRIT + MDL (m={cfg['m']})" if method == 'esprit' else LABELS.get(method, method)
            key = (name, snr)
            if key in unique:
                raise ValueError(f'повторная точка {name}, SNR={snr}; уточните glob отчётов')
            unique.add(key)
            row = dict(method=name, snr_db=snr, source=str(path), **metrics)
            if method in report.get('snr_estimation', {}):
                for metric, value in report['snr_estimation'][method].items():
                    row['snr_' + metric] = value
            records.append(row)
    output.mkdir(parents=True, exist_ok=True)
    fields = ['method', 'snr_db', 'source'] + sorted(set().union(*(r.keys() for r in records)) - {'method', 'snr_db', 'source'})
    with (output / 'summary.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(sorted(records, key=lambda r: (r['method'], r['snr_db'])))
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 9, 'axes.spines.top': False,
                         'axes.spines.right': False, 'axes.grid': True, 'grid.alpha': .25, 'pdf.fonttype': 42})
    definitions = [('ospa_mean', 'OSPA, нс', 1), ('f1', 'F1, %', 100),
                   ('precision', 'Precision, %', 100), ('recall', 'Recall, %', 100),
                   ('matched_rmse', 'Matched RMSE, нс', 1), ('count_mae', 'MAE числа лучей', 1),
                   ('inference_ms_mean', 'Среднее время на канал, мс', 1)]
    if any('snr_mae_db' in row for row in records):
        definitions.append(('snr_mae_db', 'MAE оценки SNR, дБ', 1))
    for key, label, factor in definitions:
        fig, ax = plt.subplots(figsize=(6.3, 3.8), layout='constrained')
        for method in sorted({r['method'] for r in records}):
            points = sorted((r for r in records if r['method'] == method and r.get(key) is not None),
                            key=lambda r: r['snr_db'])
            if points:
                ax.plot([r['snr_db'] for r in points], [r[key] * factor for r in points], '-o', ms=4, label=method)
        if not ax.lines:
            plt.close(fig)
            continue
        ax.set(xlabel='SNR, дБ', ylabel=label)
        if factor == 100:
            ax.set_ylim(0, 100)
        ax.legend(frameon=False, fontsize=8)
        for ext in ('pdf', 'png'):
            fig.savefig(output / f'{key}.{ext}', dpi=180)
        plt.close(fig)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    source = p.add_mutually_exclusive_group(required=True)
    source.add_argument('--reports', nargs='+', help='JSON-файлы или glob в кавычках')
    source.add_argument('--paper', action='store_true', help='рисунки статьи из paper/data')
    p.add_argument('--output', type=Path)
    args = p.parse_args(argv)
    try:
        if args.paper:
            root = Path(__file__).resolve().parents[1] / 'paper'
            destination = args.output or root / 'figures'
            paper_figures(root, destination)
        else:
            paths = sorted({Path(x).resolve() for pattern in args.reports for x in glob.glob(pattern, recursive=True)})
            if not paths:
                raise ValueError('JSON-файлы не найдены')
            destination = args.output or Path('results/figures')
            result_figures(paths, destination)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        p.error(str(exc))
    print(destination.resolve())


if __name__ == '__main__':
    main()
