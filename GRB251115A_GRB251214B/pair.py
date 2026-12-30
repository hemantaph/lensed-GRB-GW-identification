"""GBM inputs for the GRB 251115A / GRB 251214B distinct-trigger test."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
import healpy as hp
from astropy.io import fits
from astropy.coordinates import SkyCoord

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent/'short_grb_node_analysis'))
import short_grb_lib as lib

SSD = Path('/Volumes/hemantaphurailatpam@gmail.com/phd/mypackages/GRB')
DATA = SSD / 'GRB251115A_GRB251214B'
triggers = {'bn251115139':['n6','n7','n8'], 'bn251214377':['n3','n4']}
names = ['GRB251115A','GRB251214B']


def read_pair():
    curves, maps, times = [], [], []
    for bn, dets in triggers.items():
        folder = DATA/bn
        bcat, = folder.glob('glg_bcat_all_*.fit')
        trig = fits.getval(bcat,'TRIGTIME')
        times.append(trig)
        events = []
        for det in dets:
            path, = folder.glob(f'glg_tte_{det}_*.fit')
            with fits.open(path,memmap=False) as h:
                assert h[0].header['TRIGTIME']==trig
                t = h['EVENTS'].data['TIME'].astype(float)-trig
                pha = h['EVENTS'].data['PHA'].astype(int)
                eb = h['EBOUNDS'].data
                energy = (eb['E_MIN'].astype(float)+eb['E_MAX'])/2
                gt = h['GTI'].data
                gti = np.column_stack([gt['START']-trig,gt['STOP']-trig])
                assert any(lo<=-40 and hi>=60 for lo,hi in gti)
                band = np.full(len(t),-1)
                for b,(lo,hi) in enumerate(lib.BANDS):
                    band[(energy[pha]>=lo)&(energy[pha]<hi)] = b
                events.append((t,pha,band,gti))
        curves.append(dict(events=events))
        path, = folder.glob('glg_healpix_all_*.fit')
        with fits.open(path) as h:
            assert h[0].header['TRIGTIME']==trig
            assert h[1].header['ORDERING']=='NESTED' and h[1].header['NSIDE']==128
            p = hp.reorder(h[1].data['PROBABILITY'].astype(float).ravel(),n2r=True)
            assert np.isclose(p.sum(),1) and np.min(p)>=0
            maps.append(p/p.sum())
    return curves, maps, times[1]-times[0]


def bin_data(curves,delay_s,dt=.160,start=-5.,off=((-40,-10),(32,60))):
    edges = start+dt*np.arange(-12,205)
    assert off[0][1]<edges[0] and edges[-1]<off[1][0]
    d = dict(pair=' / '.join(names), earlier=names[0],later=names[1],delay_days=delay_s/86400,
             dt=dt,bands=lib.BAND_NAMES,on=[],off=[])
    for tr in curves:
        E,N = lib.bin_trigger(tr,edges)
        d['on'].append(dict(t=(edges[1:]+edges[:-1])/2,E=E,N=N))
        intervals = []
        for a,b in off:
            grid = np.linspace(a,b,1+int(np.ceil((b-a)/.25)))
            E,N = lib.bin_trigger(tr,grid)
            intervals.append(dict(t=(grid[1:]+grid[:-1])/2,E=E,N=N))
        d['off'].append({k:np.hstack([s[k] for s in intervals]) for k in ['t','E','N']})
    return d


def fit(d,method,H=49,R=41,draws=4096,colours=1000):
    pop = lib.load_population()
    if method=='joint':
        result = lib.evaluate_joint(d,pop,H=H,R=R,bg_draws=draws,col_draws=colours)
        z = result.pop('z')
        lnB = result['lnB_joint']
        curves = shared_fit(z)
        ess = result['ess_bg_joint']
    else:
        assert method=='multiband'
        result = lib.evaluate_multiband(d,pop,H=H,R=R,bg_draws=draws,run_ml=False)
        lnB = result['lnB_multi']
        curves = None
        ess = result['ess_multi']
    key = 'joint' if method=='joint' else 'multi'
    row = dict(method=method,dt=d['dt'],H=H,R=R,lnB_LC=lnB,
               lag_s=-d['dt']*result['shift_map_'+key],q=result['r_map_'+key],
               ess_bg=ess,ess_colour=result.get('ess_col',np.nan),
               lnB_morph=result.get('lnB_morph',np.nan),lnB_colour=result.get('lnB_col',np.nan))
    return row,curves


def shared_fit(z):
    x = lib.x_grid(z['H'])
    r,s = z['r_map'],z['shift_map']
    best = -np.inf
    for n in lib.NODES:
        prior = lib.markov_prior(n,x)
        edges = []
        for ep,on in enumerate(z['d']['on']):
            edges.append(lib.segment_loglik(on['N'][0],on['E'],z['bg'][0][ep],
                                            n,x*x,[1.,r][ep],[0,s][ep]))
        joint = lib.join(*edges)
        score = lib.forward(joint,prior)
        if score>best:
            best = score
            heights = lib.modal_heights(joint,prior,x*x)
    return np.array([lib.spline(heights),r*lib.spline(heights,s)])


def timing(delay_days):
    """Use the survey window and prior from grb_posterior_odds_sky_time.ipynb."""
    import json
    from scipy.integrate import quad
    def read(name):
        return json.loads((lib.LER_DIR/name).read_text())
    ru = read('meta_unlensed_powerlaw.json')['total_rate'][-1]
    rl = read('meta_lensed_powerlaw.json')['total_rate'][-1]
    multiplicity = (np.array(read('n_lensed_param_detectable_powerlaw.json')['pdet_net'])==1).sum(1)
    rl2 = rl*(multiplicity==2).sum()/(multiplicity>=2).sum()
    kde = lib.load_population()['kde_td']
    window = np.quantile(np.exp(kde.dataset[0]),.9,method='inverted_cdf')
    T = 10*365.25
    assert 0<delay_days<window<T
    iu = T*window-window**2/2
    il = quad(lambda x:(T-np.exp(x))*kde([x])[0],-np.inf,np.log(window))[0]
    prior = 365.25*rl2/ru**2*il/iu
    density = kde([np.log(delay_days)])[0]/delay_days
    btime = density*iu/il
    assert np.isclose(prior*btime,365.25*rl2/ru**2*density,rtol=1e-10,atol=0)
    return dict(window_days=window,R_U=ru,R_L2=rl2,prior=prior,p_delay_per_day=density,B_time=btime)


def sky_factors(maps):
    gbm = lib.isolate_overlapping_lobe(*maps)
    # Veres et al. (2612.45298v1), sections 2.1 and 2.2, J2000.
    pos = pd.DataFrame(dict(event=names,instrument=['LAT','UVOT'],
                            ra_deg=[330.18,330.21053],dec_deg=[-9.18,-9.16290],
                            r90_arcsec=[.36*3600,.43]))
    pos.to_csv(DATA/'LAT_UVOT_positions.csv',index=False)
    loc = SkyCoord(pos.ra_deg.to_numpy(),pos.dec_deg.to_numpy(),unit='deg')
    sep = loc[0].separation(loc[1]).rad
    var = np.sum(np.deg2rad(pos.r90_arcsec/3600)**2)/(2*np.log(10))
    refined = 2/var*np.exp(-sep**2/(2*var))
    return gbm, np.rad2deg(sep)*60, refined


def save_data(d,maps):
    np.savez_compressed(DATA/'gbm_sky_ring_nside128.npz',**dict(zip(names,maps)))
    for i,event in enumerate(names):
        frames = []
        for key in ['on','off']:
            x = d[key][i]
            frame = pd.DataFrame(x['N'].T.astype(int),columns=lib.BAND_NAMES)
            frame.insert(0,'exposure_detector_s',x['E'])
            frame.insert(0,'time_s',x['t'])
            frame.insert(0,'region',key)
            frames.append(frame)
        pd.concat(frames).sort_values('time_s').to_csv(DATA/f'{event}_counts_{round(1000*d["dt"])}ms.csv',index=False)


def verify_archive():
    """Match the bytes on the external volume to the HEASARC S3 listing."""
    from urllib.request import urlopen
    from xml.etree import ElementTree
    import hashlib
    rows = []
    host = 'https://nasa-heasarc.s3.amazonaws.com/'
    for bn in triggers:
        prefix = f'fermi/data/gbm/bursts/2025/{bn}/current/'
        with urlopen(host+'?list-type=2&prefix='+prefix,timeout=30) as response:
            listing = ElementTree.fromstring(response.read())
        files = {item.findtext('{*}Key'):item for item in listing.findall('{*}Contents')}
        for f in sorted((DATA/bn).glob('glg_*')):
            item = files[prefix+f.name]
            data = f.read_bytes()
            tag = item.findtext('{*}ETag').strip('"')
            assert len(data)==int(item.findtext('{*}Size'))
            if '-' not in tag:
                assert hashlib.md5(data).hexdigest()==tag
            rows.append(dict(trigger=bn,file=f.name,url=host+prefix+f.name,bytes=len(data),
                             etag=tag,sha256=hashlib.sha256(data).hexdigest()))
    pd.DataFrame(rows).to_csv(DATA/'heasarc_manifest.csv',index=False)
    return len(rows)


def response_check(d,sigma=.7):
    """Broaden the conditional log-ratio prior as in the paper's isolated-trigger model."""
    from scipy.special import logsumexp
    from scipy.stats import norm
    pop = lib.load_population()
    z = lib.analyse_bands(lib.to_summed(d),pop,H=49,R=41)
    kde = pop['kde_joint']
    x,y = kde.dataset
    K = kde.covariance
    dx = np.log(d['delay_days'])-x
    means = y + K[1,0]/K[0,0]*dx
    sd = np.sqrt(K[1,1]-K[1,0]**2/K[0,0]+sigma**2)
    weights = norm.logpdf(dx,scale=np.sqrt(K[0,0]))
    lp = logsumexp(weights+norm.logpdf(z['y'][:,None],means,sd),axis=1)+lib.log_cell(z['y'])
    w = (lp-logsumexp(lp))[:,None]+z['wU']
    i,j = np.unravel_index((z['L']+w).argmax(),z['L'].shape)
    z['shift_map'] = int(z['shifts'][j])
    bg = lib.average_background(z,w,z['wU'],draws=4096,seed=967)
    col = lib.colour_factor(z,d,w,z['wU'],n_col=1000,seed=968)
    morph = logsumexp(z['L']+w)-logsumexp(z['U']+z['wU'])+bg['delta']
    return dict(method='joint',dt=d['dt'],H=49,R=41,lnB_LC=morph+col['lnB_col'],
                lag_s=-d['dt']*z['shift_map'],q=np.exp(z['y'][i]),ess_bg=bg['ess_min'],
                ess_colour=col['ess_min'],lnB_morph=morph,lnB_colour=col['lnB_col'])


def plot_pair(d,model,lag,maps):
    import matplotlib.pyplot as plt
    fig,axs = plt.subplots(2,2,figsize=(10,4.8),width_ratios=[1.8,1],layout='constrained')
    gs = axs[0,1].get_gridspec()
    for ax in axs[:,1]:
        ax.remove()
    sky = fig.add_subplot(gs[:,1])
    summed = lib.to_summed(d)
    bg = lib.backgrounds(summed)[0]
    x,y = np.linspace(358,302,450),np.linspace(-38,16,440)
    for i,ax in enumerate(axs[:,0]):
        on = summed['on'][i]
        t = on['t']+lag*i
        rate = on['N'][0]/on['E']-bg[i]
        c = ['#1d6384','#b0551f'][i]
        ax.axhline(0,color='0.8',lw=.7)
        ax.step(t,rate,where='mid',lw=.85,color=c)
        ax.plot(t,model[i],lw=1.6,color='#21202d',label='Shared fit')
        ax.set(xlim=(-7,28.5),ylabel='Net rate / detector ($\\mathrm{s}^{-1}$)')
        ax.text(.97,.83,names[i],transform=ax.transAxes,ha='right',color=c,weight='bold')
        ax.spines[['top','right']].set_visible(False)
        p = maps[i]
        rank = np.argsort(-p)
        levels = p[rank[np.searchsorted(np.cumsum(p[rank]),[.9,.5])]]
        z = hp.get_interp_val(p,*np.meshgrid(x,y),lonlat=True)
        sky.contour(x,y,z,levels=levels,colors=c,linestyles=['--','-'])
    axs[0,0].legend(frameon=False,loc='upper center',bbox_to_anchor=(.57,1.0))
    axs[0,0].set_title('GBM   ·   10–300 keV')
    axs[1,0].set_xlabel(f'Time from trigger (s), second burst shifted by +{lag:.2f} s')
    sky.scatter(330.21053,-9.16290,marker='+',s=90,c='black',label='UVOT')
    sky.set(xlim=(358,302),ylim=(-38,16),xlabel='RA (deg)',ylabel='Dec (deg)',
            title='GBM 50% and 90% contours')
    sky.legend(frameon=False)
    sky.set_aspect('equal')
    fig.savefig(DATA/'light_curves_and_sky.pdf',bbox_inches='tight')
    plt.show()
