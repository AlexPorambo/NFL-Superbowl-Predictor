from pathlib import Path
from datetime import date
import html
import base64
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.ensemble import RandomForestClassifier

ROOT = Path(__file__).resolve().parent
DATA = ROOT / 'data'
FEATURES = ['Off_PPG','Off_Rush_YPG','Off_Pass_YPG','Off_Total_YPG','Def_PPG','Def_Rush_YPG','Def_Pass_YPG','Def_Total_YPG']
DIFF = ['diff_' + x for x in FEATURES]
NAMES = {'ARI':'Arizona Cardinals','ATL':'Atlanta Falcons','BAL':'Baltimore Ravens','BUF':'Buffalo Bills','CAR':'Carolina Panthers','CHI':'Chicago Bears','CIN':'Cincinnati Bengals','CLE':'Cleveland Browns','DAL':'Dallas Cowboys','DEN':'Denver Broncos','DET':'Detroit Lions','GB':'Green Bay Packers','HOU':'Houston Texans','IND':'Indianapolis Colts','JAX':'Jacksonville Jaguars','KC':'Kansas City Chiefs','LA':'Los Angeles Rams','LAC':'Los Angeles Chargers','LV':'Las Vegas Raiders','MIA':'Miami Dolphins','MIN':'Minnesota Vikings','NE':'New England Patriots','NO':'New Orleans Saints','NYG':'New York Giants','NYJ':'New York Jets','PHI':'Philadelphia Eagles','PIT':'Pittsburgh Steelers','SEA':'Seattle Seahawks','SF':'San Francisco 49ers','TB':'Tampa Bay Buccaneers','TEN':'Tennessee Titans','WAS':'Washington Commanders'}
ALIASES = {v:k for k,v in NAMES.items()}
ALIASES.update({'St. Louis Rams':'LA','San Diego Chargers':'LAC','Oakland Raiders':'LV','Washington Redskins':'WAS','Washington Football Team':'WAS'})
COLORS = {'ARI':'#97233F','ATL':'#A71930','BAL':'#9E7C0C','BUF':'#00338D','CAR':'#0085CA','CHI':'#C83803','CIN':'#FB4F14','CLE':'#FF3C00','DAL':'#869397','DEN':'#FB4F14','DET':'#0076B6','GB':'#FFB612','HOU':'#A71930','IND':'#002C5F','JAX':'#D7A22A','KC':'#E31837','LA':'#FFA300','LAC':'#0080C6','LV':'#A5ACAF','MIA':'#008E97','MIN':'#4F2683','NE':'#C60C30','NO':'#D3BC8D','NYG':'#0B2265','NYJ':'#125740','PHI':'#004C54','PIT':'#FFB612','SEA':'#69BE28','SF':'#AA0000','TB':'#D50A0A','TEN':'#4B92DB','WAS':'#FFB612'}
DIVISIONS = {'AFC East':['BUF','MIA','NE','NYJ'],'AFC North':['BAL','CIN','CLE','PIT'],'AFC South':['HOU','IND','JAX','TEN'],'AFC West':['DEN','KC','LAC','LV'],'NFC East':['DAL','NYG','PHI','WAS'],'NFC North':['CHI','DET','GB','MIN'],'NFC South':['ATL','CAR','NO','TB'],'NFC West':['ARI','LA','SF','SEA']}
CONFERENCES = {t:d.split()[0] for d,teams in DIVISIONS.items() for t in teams}
TEAM_DIVISION = {t:d for d,teams in DIVISIONS.items() for t in teams}
CURRENT = date.today().year if date.today().month >= 3 else date.today().year-1

BRAND = 'FOURTH DOWN ANALYTICS'
LOGO_PATH = ROOT / 'assets' / 'nfl-logo.png'
def logo_markup():
    if LOGO_PATH.is_file():
        encoded = base64.b64encode(LOGO_PATH.read_bytes()).decode('ascii')
        return f'<img class="brand-logo" src="data:image/png;base64,{encoded}" alt="NFL shield">'
    return '<span class="brand-monogram">FD</span>'
SECONDARY = {'ARI':'#FFB612','ATL':'#000000','BAL':'#241773','BUF':'#C60C30','CAR':'#101820','CHI':'#0B162A','CIN':'#000000','CLE':'#311D00','DAL':'#003594','DEN':'#002244','DET':'#B0B7BC','GB':'#203731','HOU':'#03202F','IND':'#A2AAAD','JAX':'#006778','KC':'#FFB81C','LA':'#003594','LAC':'#FFC20E','LV':'#000000','MIA':'#FC4C02','MIN':'#FFC62F','NE':'#002244','NO':'#101820','NYG':'#A71930','NYJ':'#FFFFFF','PHI':'#A5ACAF','PIT':'#101820','SEA':'#002244','SF':'#B3995D','TB':'#FF7900','TEN':'#0C2340','WAS':'#5A1414'}
st.set_page_config(page_title='Fourth Down Analytics | NFL Forecast', page_icon=':material/query_stats:', layout='wide', initial_sidebar_state='expanded')
st.markdown('''<style>
@import url('https://fonts.googleapis.com/css2?family=Barlow+Condensed:wght@600;700;800;900&family=Manrope:wght@500;600;700;800&display=swap');
:root {--accent:#4cc9f0} html,body,[class*="css"]{font-family:Manrope,sans-serif;font-weight:600}
[data-testid="stAppViewContainer"]{background:radial-gradient(ellipse at 80% -20%,#204969 0%,#0b1525 40%,#090d15 100%);color:#f2f5fb}
[data-testid="stSidebar"]{background:#0b1422;border-right:1px solid #23344c}
h1,h2,h3{font-family:'Barlow Condensed',sans-serif!important;letter-spacing:.025em}
h1{font-size:3.3rem!important;font-weight:900!important}h2{font-size:2rem!important}
[data-testid="stMetric"]{background:#111d2e;border:1px solid #263a53;border-radius:14px;padding:18px 20px;transition:transform .2s,border-color .2s}
[data-testid="stMetric"]:hover{transform:translateY(-3px);border-color:#4cc9f0;box-shadow:0 0 28px #279bdb66}
[data-testid="stMetricLabel"]{color:#9caec5}[data-testid="stMetricValue"]{color:#f3f8ff}
.stButton>button{background:#142b41;color:#eff7ff;border:1px solid #2e587a;border-radius:10px}
.stButton>button:hover{background:#1b3b56;color:white;border-color:#4cc9f0;box-shadow:0 0 28px #279bdb66}
[data-testid="stDataFrame"]{border:1px solid #263a53;border-radius:12px}
.hero{border:1px solid #2c425d;background:linear-gradient(105deg,#132840 0%,#101c2d 60%,#11253c 100%);border-radius:18px;padding:25px 30px;margin:6px 0 24px;box-shadow:0 0 34px #248dcc2e}
.eyebrow{color:#7fd5f4;letter-spacing:.2em;font-size:.72rem;font-weight:700;text-transform:uppercase}
.hero-title{font:900 3.2rem 'Barlow Condensed',sans-serif;line-height:1.08;margin:8px 0 10px}
.hero-sub{color:#b2c2d7;max-width:780px;line-height:1.6;font-size:.92rem}
.team-tile{border:1px solid #2b3d54;border-left:5px solid var(--team);background:linear-gradient(110deg,color-mix(in srgb,var(--team) 22%,#101b2a),#111e2e 80%);border-radius:12px;padding:17px 20px;margin:6px 0 12px;transition:transform .18s,box-shadow .18s,border-color .18s}
.team-tile:hover{transform:translateY(-3px);box-shadow:0 0 28px color-mix(in srgb,var(--team) 46%,transparent),0 0 48px color-mix(in srgb,var(--secondary) 25%,transparent);border-color:var(--team)}
.tile-label{color:#9aadc3;font-size:.73rem;letter-spacing:.1em;text-transform:uppercase}
.tile-name{font:800 1.55rem 'Barlow Condensed',sans-serif;margin:5px 0}.tile-value{font:900 2.45rem 'Barlow Condensed',sans-serif}
.pill{display:inline-block;border:1px solid #34506d;border-radius:100px;padding:5px 11px;color:#bcd5e8;font-size:.75rem;margin-top:10px}
.brand-row{display:flex;align-items:center;gap:12px;margin:4px 0 18px}
.brand-logo{width:48px;height:55px;object-fit:contain;filter:drop-shadow(0 0 11px #76cfff88)}
.brand-monogram{width:48px;height:48px;border:1px solid #63b8ec;border-radius:12px;display:grid;place-items:center;font:900 1.5rem 'Barlow Condensed',sans-serif;background:#193c5b;box-shadow:0 0 18px #399ad666}
.brand-name{font:900 1.5rem 'Barlow Condensed',sans-serif;letter-spacing:.06em;line-height:1.1}
.brand-tag{font:800 .61rem Manrope,sans-serif;letter-spacing:.13em;color:#9dcbe8;margin-top:6px}
</style>''',unsafe_allow_html=True)

def banner(kicker,title,subtitle):
    st.markdown(f'<div class="hero"><div class="eyebrow">{html.escape(kicker)}</div><div class="hero-title">{html.escape(title)}</div><div class="hero-sub">{html.escape(subtitle)}</div></div>',unsafe_allow_html=True)

def tile(team, label, value):
    color=COLORS.get(team,'#4cc9f0')
    st.markdown(f'<div class="team-tile" style="--team:{color};--secondary:{SECONDARY.get(team,'#4cc9f0')}"><div class="tile-label">{html.escape(label)}</div><div class="tile-name">{html.escape(NAMES.get(team,team))}</div><div class="tile-value">{html.escape(str(value))}</div></div>',unsafe_allow_html=True)

def normalize_team(x):
    return ALIASES.get(str(x),str(x))

@st.cache_data(show_spinner=False)
def historical_data():
    training=pd.read_csv(DATA/'nfl_training_data.csv')
    stats=pd.read_csv(DATA/'nfl_historical_stats.csv')
    return training,stats

@st.cache_data(show_spinner=False)
def seasons_available():
    found=set()
    for p in DATA.glob('nfl_stats_*.csv'):
        try: found.add(int(p.stem.split('_')[-1]))
        except ValueError: pass
    for p in DATA.glob('nfl_*_stats.csv'):
        try: found.add(int(p.stem.split('_')[1]))
        except ValueError: pass
    if (DATA/'nfl_historical_stats.csv').exists(): found.add(2025)
    return sorted(found,reverse=True)

@st.cache_data(show_spinner=False)
def season_stats(season):
    p=DATA/f'nfl_stats_{season}.csv'
    if not p.exists(): p=DATA/f'nfl_{season}_stats.csv'
    if p.exists(): df=pd.read_csv(p)
    else:
        _,history=historical_data()
        df=history[history['Season']==season].copy()
    df['Team']=df['Team'].map(normalize_team)
    required=['Team','Games']+FEATURES
    if df.empty or df[required].isna().any().any() or df['Team'].duplicated().any():
        raise ValueError(f'Invalid or missing statistics for season {season}')
    return df.set_index('Team').sort_index()

@st.cache_resource(show_spinner=False)
def model_for(season):
    training,_=historical_data()
    train=training[training['season']<season]
    if train.empty: raise ValueError('No prior-season training data available.')
    model=RandomForestClassifier(n_estimators=300,max_depth=4,min_samples_leaf=5,random_state=42)
    model.fit(train[DIFF],train['home_win'])
    return model

@st.cache_data(show_spinner=False)
def probability_matrix(season):
    df=season_stats(season)
    model=model_for(season)
    teams=sorted(df.index)
    arr=df.loc[teams,FEATURES].to_numpy(dtype=float)
    n=len(teams)
    diff=(arr[:,None,:]-arr[None,:,:]).reshape(-1,len(FEATURES))
    probs=model.predict_proba(pd.DataFrame(diff,columns=DIFF))[:,1].reshape(n,n)
    # Symmetric neutral-site approximation: P(A beats B) + P(B beats A) = 1
    neutral=(probs+(1-probs.T))/2
    np.fill_diagonal(neutral,0.5)
    return pd.DataFrame(neutral,index=teams,columns=teams)

@st.cache_data(show_spinner=False)
def power_rankings(season):
    mat=probability_matrix(season)
    df=season_stats(season)
    teams=mat.index.tolist()
    avg=(mat.sum(axis=1)-0.5)/(len(teams)-1)
    out=pd.DataFrame({'Team':teams,'Strength':avg.values,'Games':df.loc[teams,'Games'].astype(int).values,'Points For':df.loc[teams,'Off_PPG'].values,'Points Against':df.loc[teams,'Def_PPG'].values})
    out=out.sort_values('Strength',ascending=False).reset_index(drop=True)
    out.insert(0,'Rank',np.arange(1,len(out)+1))
    return out

@st.cache_data(show_spinner=False,ttl=3600)
def season_schedule(season):
    try: import nflreadpy as nfl
    except ImportError: raise RuntimeError('Install nflreadpy: pip install nflreadpy')
    df=nfl.load_schedules(seasons=[season]).to_pandas()
    df=df[df['game_type']=='REG'].copy()
    for c in ['home_team','away_team']: df[c]=df[c].map(normalize_team)
    df['home_score']=pd.to_numeric(df['home_score'],errors='coerce')
    df['away_score']=pd.to_numeric(df['away_score'],errors='coerce')
    df=df[df['home_team'].isin(NAMES)&df['away_team'].isin(NAMES)]
    return df

def records_from_schedule(games,teams):
    wins={t:0.0 for t in teams}; losses={t:0.0 for t in teams}; points={t:0.0 for t in teams}
    for g in games.itertuples(index=False):
        a,b=g.home_team,g.away_team
        if pd.isna(g.home_score) or pd.isna(g.away_score): continue
        x,y=float(g.home_score),float(g.away_score)
        if x>y: wins[a]+=1;losses[b]+=1
        elif y>x: wins[b]+=1;losses[a]+=1
        else: wins[a]+=.5;wins[b]+=.5;losses[a]+=.5;losses[b]+=.5
        points[a]+=x-y;points[b]+=y-x
    return wins,losses,points

def choose_seeds(wins,losses,points,teams):
    # Approximation only: official NFL tiebreakers are more complex.
    def score(t):
        games=wins[t]+losses[t]
        return (wins[t]/games if games else 0.0,wins[t],points[t],t)
    result={}
    for conf in ['AFC','NFC']:
        div_winners=[max([t for t in group if t in teams],key=score) for d,group in DIVISIONS.items() if d.startswith(conf)]
        division_seed=sorted(div_winners,key=score,reverse=True)
        other=sorted([t for t in teams if CONFERENCES[t]==conf and t not in div_winners],key=score,reverse=True)[:3]
        result[conf]=division_seed+other
    return result

def bracket_games(seeds, matrix, rng, stats=None, matchups=None):
    # Seeds are ordered 1 to 7. Higher seed hosts. Division round reseeds.
    advancing={}
    finalists=[]
    for conf in ['AFC','NFC']:
        s=seeds[conf]
        if stats is not None:
            for t in s: stats[t]['Playoffs']+=1
        wc=[(s[1],s[6]),(s[2],s[5]),(s[3],s[4])]
        winners=[s[0]]
        for a,b in wc:
            if matchups is not None: matchups[tuple(sorted((a,b)))]=matchups.get(tuple(sorted((a,b))),0)+1
            winner=a if rng.random()<matrix.loc[a,b] else b
            winners.append(winner)
        if stats is not None:
            for t in winners: stats[t]['Divisional']+=1
        seed_index={t:i for i,t in enumerate(s)}
        # No.1 seed hosts lowest remaining seed; other two play.
        remaining=sorted(winners[1:],key=lambda t:seed_index[t])
        div=[(s[0],remaining[-1]),(remaining[0],remaining[1])]
        conf_teams=[a if rng.random()<matrix.loc[a,b] else b for a,b in div]
        if stats is not None:
            for t in conf_teams: stats[t]['Conference']+=1
        conf_teams.sort(key=lambda t:seed_index[t])
        champ=conf_teams[0] if rng.random()<matrix.loc[conf_teams[0],conf_teams[1]] else conf_teams[1]
        if stats is not None: stats[champ]['Super Bowl']+=1
        finalists.append(champ)
    winner=finalists[0] if rng.random()<matrix.loc[finalists[0],finalists[1]] else finalists[1]
    if stats is not None: stats[winner]['Champion']+=1
    return winner

@st.cache_data(show_spinner='Running season forecast...')
def forecast(season,simulations):
    schedule=season_schedule(season)
    matrix=probability_matrix(season)
    teams=matrix.index.tolist()
    completed=schedule[schedule['home_score'].notna()&schedule['away_score'].notna()].copy()
    upcoming=schedule[~(schedule['home_score'].notna()&schedule['away_score'].notna())].copy()
    base_w,base_l,base_p=records_from_schedule(completed,teams)
    current_seeds=choose_seeds(base_w,base_l,base_p,teams)
    rng=np.random.default_rng(2026+season)
    stats={t:{k:0 for k in ['Playoffs','Divisional','Conference','Super Bowl','Champion']} for t in teams}
    matchups={}
    upcoming_pairs=list(upcoming[['home_team','away_team']].itertuples(index=False,name=None))
    for _ in range(simulations):
        w=base_w.copy();l=base_l.copy();p=base_p.copy()
        for a,b in upcoming_pairs:
            # Neutral model; no home advantage or point-spread model.
            if rng.random()<matrix.loc[a,b]:w[a]+=1;l[b]+=1;p[a]+=1;p[b]-=1
            else:w[b]+=1;l[a]+=1;p[b]+=1;p[a]-=1
        seeds=choose_seeds(w,l,p,teams)
        bracket_games(seeds,matrix,rng,stats,matchups)
    output=pd.DataFrame([{'Team':t,**{k:v/simulations for k,v in d.items()}} for t,d in stats.items()])
    output=output.sort_values('Champion',ascending=False).reset_index(drop=True)
    matchup_table=pd.DataFrame([{'Team A':a,'Team B':b,'Probability':count/simulations} for (a,b),count in matchups.items()]).sort_values('Probability',ascending=False) if matchups else pd.DataFrame(columns=['Team A','Team B','Probability'])
    # Separate simulation for hypothetical playoffs if the season ended today.
    now={t:{k:0 for k in ['Playoffs','Divisional','Conference','Super Bowl','Champion']} for t in teams}
    for _ in range(simulations): bracket_games(current_seeds,matrix,rng,now)
    today=pd.DataFrame([{'Team':t,**{k:v/simulations for k,v in d.items()}} for t,d in now.items()]).sort_values('Champion',ascending=False)
    return output,matchup_table,current_seeds,today,len(completed),len(upcoming),base_w,base_l

def percent_chart(df,col,title,limit=20):
    data=df.nlargest(limit,col).sort_values(col).copy()
    data['Name']=data['Team'].map(NAMES)
    data['Pct']=data[col]*100
    fig=go.Figure(go.Bar(x=data['Pct'],y=data['Name'],orientation='h',marker_color=[COLORS.get(t,'#4cc9f0') for t in data['Team']],text=[f'{v:.1f}%' for v in data['Pct']],textposition='outside',hovertemplate='%{y}<br>%{x:.2f}%<extra></extra>'))
    fig.update_layout(title=title,template='plotly_dark',paper_bgcolor='rgba(0,0,0,0)',plot_bgcolor='rgba(0,0,0,0)',height=max(410,35*len(data)+100),margin=dict(l=10,r=55,t=55,b=20),xaxis=dict(range=[0,max(5,data['Pct'].max()*1.15)],title='Probability (%)'),yaxis_title=None,showlegend=False,font=dict(family='Manrope',size=12))
    st.plotly_chart(fig,use_container_width=True)

def show_table(df,percentage_cols):
    d=df.copy()
    d['Team']=d['Team'].map(lambda t:NAMES.get(t,t))
    for c in percentage_cols: d[c]=(d[c]*100).round(2)
    st.dataframe(d,hide_index=True,use_container_width=True)

try:
    choices=seasons_available()
    if not choices: st.error('No season statistics found in data/.');st.stop()
    default=choices[0]
except Exception as exc:
    st.error(f'Could not load seasons: {exc}');st.stop()

with st.sidebar:
    st.markdown(f'<div class="brand-row">{logo_markup()}<div><div class="brand-name">{BRAND}</div><div class="brand-tag">NFL PREDICTIVE ANALYTICS</div></div></div>',unsafe_allow_html=True)
    page=st.radio('Explore',['Overview','Matchup Predictor','Power Rankings','Playoff Forecast','Model Performance'],label_visibility='collapsed')
    st.divider()
    season=st.selectbox('Season',choices,index=0,format_func=lambda s:f'{s} Season')
    st.caption('Data-driven football analytics')
    st.caption('Model: Random Forest | Historical playoff training')
    st.caption('Current-season estimates are experimental.')

try:
    matrix=probability_matrix(season)
    stats=season_stats(season)
except Exception as exc:
    st.error(f'Could not load season {season}: {exc}');st.stop()

if page=='Overview':
    banner('SEASON INTELLIGENCE',f'{season} NFL FORECAST','Explore model-estimated team strength, head-to-head matchups, and hypothetical playoff outcomes. Historical results and current-season projections are labeled separately.')
    rank=power_rankings(season)
    cols=st.columns(3)
    for col,(_,row) in zip(cols,rank.head(3).iterrows()):
        with col: tile(row['Team'],f"POWER RANK #{int(row['Rank'])}",f"{row['Strength']:.1%}")
    st.subheader('League strength')
    rank['Win chance']=rank['Strength']
    percent_chart(rank,'Win chance','Average neutral-site win probability',16)
    if season>2025: st.info('In-season estimates use partial-season statistics and a model trained on completed-season playoff games. Interpret probabilities cautiously.')
    else:
        path=DATA/'playoff_probabilities_2025.csv'
        if path.exists():
            saved=pd.read_csv(path)
            st.subheader('Saved 2025 playoff simulation')
            percent_chart(saved,'Champion','Historical championship probabilities',14)

elif page=='Matchup Predictor':
    banner('HEAD TO HEAD',f'{season} MATCHUP PREDICTOR','Compare two NFL teams using the same eight statistical features as the trained playoff model.')
    teams=matrix.index.tolist()
    a_col,b_col=st.columns(2)
    with a_col: a=st.selectbox('Team A',teams,index=teams.index('SEA') if 'SEA' in teams else 0,format_func=lambda t:NAMES.get(t,t))
    with b_col: b=st.selectbox('Team B',teams,index=teams.index('DEN') if 'DEN' in teams else min(1,len(teams)-1),format_func=lambda t:NAMES.get(t,t))
    if a==b:st.warning('Select two different teams.')
    else:
        p=float(matrix.loc[a,b]);c1,c2=st.columns(2)
        with c1:tile(a,'NEUTRAL-SITE WIN CHANCE',f'{p:.1%}')
        with c2:tile(b,'NEUTRAL-SITE WIN CHANCE',f'{1-p:.1%}')
        st.progress(p)
        st.caption('The model averages both home/away feature orientations; it does not explicitly model home-field advantage.')
        comparison=pd.DataFrame({NAMES[a]:stats.loc[a,FEATURES].values,NAMES[b]:stats.loc[b,FEATURES].values},index=['Points scored / game','Rushing yards / game','Passing yards / game','Total yards / game','Points allowed / game','Rushing yards allowed / game','Passing yards allowed / game','Total yards allowed / game'])
        st.subheader('Statistical comparison')
        st.dataframe(comparison.round(2),use_container_width=True)
    if season>=CURRENT:st.warning('Provisional: partial-season inputs have not been separately backtested for this use case.')

elif page=='Power Rankings':
    banner('LEAGUE TABLE',f'{season} POWER RANKINGS','Each team is ranked by its average predicted neutral-site win probability against the other 31 teams.')
    rankings=power_rankings(season)
    cols=st.columns(3)
    for col,(_,r) in zip(cols,rankings.head(3).iterrows()):
        with col:tile(r['Team'],f"RANK #{int(r['Rank'])}",f"{r['Strength']:.1%}")
    percent_chart(rankings,'Strength','All 32 teams',32)
    show_table(rankings,['Strength'])
    st.caption('These are comparative model strength ratings, not probabilities of making the playoffs.')

elif page=='Playoff Forecast':
    banner('POSTSEASON LAB',f'{season} PLAYOFF FORECAST','Simulate the remaining schedule, estimate playoff qualification, and examine a hypothetical bracket if the regular season ended today.')
    simulations=st.select_slider('Monte Carlo simulations',options=[250,500,1000,2000],value=1000)
    if st.button('Run playoff forecast',type='primary'):
        try:
            result=forecast(season,simulations)
            st.session_state[f'forecast_{season}_{simulations}']=result
        except Exception as exc:
            st.error(f'Forecast unavailable: {exc}')
            st.info('Ensure nflreadpy is installed and you can access the season schedule. This feature requires a schedule with completed scores and future fixtures.')
    key=f'forecast_{season}_{simulations}'
    if key in st.session_state:
        odds,matchups,seeds,today,played,left,wins,losses=st.session_state[key]
        st.caption(f'{played} completed regular-season games | {left} games remaining | {simulations:,} simulations')
        st.subheader('Projected playoff qualification')
        percent_chart(odds,'Playoffs','Chance to reach the postseason',32)
        st.subheader('Projected Super Bowl winner')
        cols=st.columns(3)
        for col,(_,r) in zip(cols,odds.head(3).iterrows()):
            with col:tile(r['Team'],'CHAMPIONSHIP CHANCE',f"{r['Champion']:.1%}")
        percent_chart(odds,'Champion','Super Bowl championship probability',20)
        st.subheader('Playoff matchup possibilities')
        st.caption('Most frequently simulated Wild Card matchups, conditional on the approximate standings and remaining schedule.')
        if not matchups.empty:
            display=matchups.head(20).copy()
            display['Team A']=display['Team A'].map(NAMES)
            display['Team B']=display['Team B'].map(NAMES)
            display['Probability']=(display['Probability']*100).round(1)
            st.dataframe(display,hide_index=True,use_container_width=True)
        st.divider()
        st.subheader('If the season ended today')
        st.caption('The following bracket is based on current win percentages and simplified tiebreakers. It is not an official NFL playoff seeding projection.')
        for conf in ['AFC','NFC']:
            st.markdown(f'**{conf} provisional seeds**')
            for i,t in enumerate(seeds[conf],1):
                st.write(f'{i}. {NAMES[t]} — {wins[t]:g}–{losses[t]:g}')
            s=seeds[conf]
            st.caption(f'Wild Card: #{2} {NAMES[s[1]]} vs #{7} {NAMES[s[6]]}  |  #{3} {NAMES[s[2]]} vs #{6} {NAMES[s[5]]}  |  #{4} {NAMES[s[3]]} vs #{5} {NAMES[s[4]]}; #{1} {NAMES[s[0]]} has a bye')
        percent_chart(today,'Champion','Champion odds if the playoffs began today',20)
        st.subheader('Full simulated outcomes')
        show_table(odds,['Playoffs','Divisional','Conference','Super Bowl','Champion'])
        st.warning('Forecast limitations: no official NFL tiebreakers, no home-field effect, no injuries or trades, no game-level scoring model, and no historical in-season validation. Remaining games are simulated using season-to-date strength. Use as an experimental scenario tool, not a calibrated betting forecast.')
    else:st.info('Choose a simulation count and select Run playoff forecast to generate the current-season outlook.')

elif page=='Model Performance':
    banner('MODEL VALIDATION','HISTORICAL PERFORMANCE','Walk-forward validation of playoff-game win probabilities across 2015–2025.')
    a,b,c=st.columns(3)
    a.metric('Accuracy','61.65%');b.metric('Log loss','0.6365');c.metric('Brier score','0.2233')
    st.caption('133 out-of-sample playoff games. These metrics do not validate current-season forecasts.')
    p=DATA/'calibration_summary.csv'
    if p.exists():
        calibration=pd.read_csv(p)
        fig=px.scatter(calibration,x='Average_Prediction',y='Actual_Win_Rate',size='Games',hover_data=['Games'],template='plotly_dark',labels={'Average_Prediction':'Predicted win rate','Actual_Win_Rate':'Observed win rate'})
        fig.add_shape(type='line',x0=0,y0=0,x1=1,y1=1,line=dict(color='#80d8f7',dash='dash'))
        fig.update_layout(paper_bgcolor='rgba(0,0,0,0)',plot_bgcolor='rgba(0,0,0,0)',xaxis_range=[0,1],yaxis_range=[0,1])
        st.plotly_chart(fig,use_container_width=True)
        st.dataframe(calibration,hide_index=True,use_container_width=True)
        st.caption('The extreme probability bins contain very few games; calibration uncertainty is substantial.')

st.divider()
st.caption('FOURTH DOWN ANALYTICS  |  Independent machine-learning portfolio project  |  Not affiliated with the NFL or its teams.')
