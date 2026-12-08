"""Per-block CWM versus ART differences in the mechanism study."""
import numpy as np
REGIMES = {'rotating': 'Anisotropic rotation', 'additive': 'Additive disturbance',
           'gain': 'Positive gain', 'isotropic': 'Spherical hidden rotation'}
def current_figure(summary,paper):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    comparisons=['cwm']
    names=['CWM']
    fig,axes=plt.subplots(4,1,figsize=(7.2,5.4))
    for ax,regime in zip(axes.flat,REGIMES):
        record=next(r for r in summary['analyses'] if r['regime']==regime and r['condition']=='q_only')
        for index,method in enumerate(comparisons):
            values=[s['metrics']['nmse'][method]-s['metrics']['nmse']['adaptive_transport'] for s in record['point_estimates']['per_seed']]
            y=index+np.linspace(-.15,.15,len(values))
            ax.scatter(values,y,s=23,alpha=.8,color='#315f8c')
        ax.axvline(0,color='0.35',lw=.8);ax.set_yticks(range(1),names,fontsize=11);ax.invert_yaxis()
        ax.tick_params(axis='x',labelsize=10)
        ax.set_title(REGIMES[regime],fontsize=12);ax.set_xlabel('Comparator minus ART NMSE',fontsize=10);ax.grid(axis='x',alpha=.2)
    fig.tight_layout();(paper/'figures').mkdir(exist_ok=True)
    fig.savefig(paper/'figures/current_paired_effects.pdf');plt.close(fig)
