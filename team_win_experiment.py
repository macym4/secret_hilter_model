"""Paired full-game continuations: one common team-win objective for all six actions."""
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from copy import deepcopy
from datetime import datetime, timezone
from hashlib import sha256
from itertools import combinations
import csv
import json
import math
from pathlib import Path
import pickle
from time import perf_counter
from random import Random

import experiment as ex
import models
from replay import use_settings, capture_settings
from simulation import next_actor

COMBINATIONS = tuple((p,r) for p in ('R','B') for r in ex.RESPONSES)


def exact_majority(probabilities):
    """Poisson-binomial majority for a fixed hypothetical ticket, not mean-voter noise."""
    masses=[1.0]
    for p in probabilities:
        new=[0.0]*(len(masses)+1)
        for yes,mass in enumerate(masses):
            new[yes]+=mass*(1-p)
            new[yes+1]+=mass*p
        masses=new
    return sum(masses[len(probabilities)//2+1:])


def immediate_risks(checkpoint):
    game,agents,store=checkpoint
    liberals=[s for s in game.alive if game.project(s)['role']=='L']
    # A diagnostic for when Jerry is eligible again, NOT the next legal nomination.
    ticket_acceptance=[]
    settings=ex.policy_parameters()
    for p in game.alive:
        for c in game.alive:
            if p==c or 1 not in (p,c):
                continue
            votes=[]
            for voter in game.alive:
                view=game.project(voter)
                view.update(president=p,chancellor=c,election_number=max(2,game.election_number+1),tracker=0)
                mind=agents[voter].mind
                if view['role']=='L':
                    prob=float(models.liberal_approval(view,mind.posterior,settings,audience=agents[voter].public_mind.posterior))
                else:
                    prob=models.fascist_approval(view,mind.posterior,settings)
                votes.append(prob)
            ticket_acceptance.append(exact_majority(votes))
    measurement=ex.measure_listeners(checkpoint)
    return dict(kristof_suspicion_of_ryan=models.marginal(agents[4].mind.posterior,2),
        kristof_suspicion_of_jerry=measurement['kristof_suspicion_of_jerry'],
        kristof_suspicion_of_daniel=measurement['kristof_suspicion_of_daniel'],
        kristof_exactly_one_fascist=measurement['kristof_exactly_one_fascist'],
        daniel_credibility_of_jerry=store.row(0).rating(1),
        mean_credibility_of_jerry=sum(store.row(s).rating(1) for s in game.alive if s!=1)/(len(game.alive)-1),
        liberal_listeners_who_know_jerry_fascist=sum(models.exposed(agents[s].mind.posterior,1) for s in liberals),
        mean_liberal_suspicion_of_jerry=sum(models.marginal(agents[s].mind.posterior,1) for s in liberals)/len(liberals),
        mean_hypothetical_jerry_ticket_approval=sum(ticket_acceptance)/len(ticket_acceptance),
        policy_race_only_proxy=models.race_win(game.policies['R'],game.policies['B'],models.public_red_rate(game.policies)))


def continue_branch(checkpoint, sample_seed, max_actions=2000, shuffle_remaining=False):
    game,agents,store=deepcopy(checkpoint)
    game.rng.seed(f'{sample_seed}:deck')
    if shuffle_remaining:
        if Counter(game.deck)!=Counter(R=9,B=5) or game.draw_position!=3:
            raise ValueError('Expected untouched 14-card remainder after forced RRB opening.')
        game.deck=list('R'*9+'B'*5)
        Random(f'{sample_seed}:initial_remaining').shuffle(game.deck)
        game.initial['deck']=list('RRB')+list(game.deck)
    initial_remaining_deck=''.join(game.deck)
    initial_round=game.round
    initial_report_followups=[]
    executions=[]
    card_decisions=[]
    nominations=[]
    for seat,agent in enumerate(agents):
        agent.rng.seed(f'{sample_seed}:agent:{seat}')
    last_speaker=1
    start=perf_counter()
    command_start=len(game.commands)
    liberals=[s for s in game.alive if game.project(s)['role']=='L']
    risk=dict(jerry_later_nominations=0,jerry_later_governments_passed=0,
              jerry_later_governments_rejected=0,jerry_executed=False,
              jerry_later_support_actions=0)
    risk.update(ryan_later_nominations=0,ryan_later_governments_passed=0,ryan_later_governments_rejected=0,ryan_executed=False)
    support_updates=[]
    vote_decisions=[]
    max_suspicion=models.marginal(agents[4].mind.posterior,1)
    exposed=any(models.exposed(agents[s].mind.posterior,1) for s in liberals if s!=0)
    steps=0
    error=None
    try:
        while not game.winner and steps < max_actions:
            seat,last_speaker=next_actor(game,agents,last_speaker)
            action=agents[seat].choose(game.project(seat))
            if game.project(seat)['phase'] in ('president_discard','chancellor_policy') and getattr(agents[seat],'last_card_decision',None):
                card_decisions.append(dict(step=steps,seat=seat,**deepcopy(agents[seat].last_card_decision)))
            if action.get('type')=='execute':
                mind=agents[seat].mind
                executions.append(dict(step=steps,execution_number=len(executions)+1,round=game.round,shooter=seat,shooter_role=game.roles[seat],target=action['target'],red=game.policies['R'],blue=game.policies['B'],jerry_hitler_probability=models.marginal(mind.posterior,1,'H'),ryan_hitler_probability=models.marginal(mind.posterior,2,'H'),target_hitler_probability=models.marginal(mind.posterior,action['target'],'H'),candidate_hitler_probabilities={a['target']:models.marginal(mind.posterior,a['target'],'H') for a in game.legal_actions(seat)},decision_rule='max P(Hitler)' if game.roles[seat]=='L' else 'min P(fascist team)'))
            if action.get('type')=='nominate':
                nominations.append(dict(step=steps,president=seat,chancellor=action['target'],red=game.policies['R'],blue=game.policies['B']))
            if seat==1 and action.get('intent')=='hand_report' and action.get('source')==ex.SOURCE and game.round==initial_round:
                initial_report_followups.append(dict(step=steps,action=action))
            before_support=[models.marginal(a.mind.posterior,2) for a in agents]
            if action.get('type')=='vote' and game.project(seat)['role']=='L':
                vote_decisions.append(dict(step=steps,seat=seat,**getattr(agents[seat],'last_vote',{})))
            offset=len(game.events)
            game.apply(seat,action)
            for observer,agent in enumerate(agents):
                agent.observe(game.project(observer))
            for event in game.events[offset:]:
                kind,data=event['kind'],event['data']
                for target,name in ((2,'ryan'),):
                    if kind=='nominated' and data['target']==target:
                        risk[name+'_later_nominations']+=1
                    if kind=='votes' and target in (data['context']['president'],data['context']['chancellor']):
                        risk[name+'_later_governments_passed' if data['passed'] else name+'_later_governments_rejected']+=1
                    if kind=='executed' and data['target']==target:
                        risk[name+'_executed']=True
                support=(kind=='nominated' and data.get('target')==2 or kind=='dialogue' and data.get('target')==2 and data.get('intent') in ('agreement','proposal','recommendation'))
                if support and event['actors'][0]==1:
                    for listener in game.alive:
                        after=models.marginal(agents[listener].mind.posterior,2)
                        support_updates.append(dict(step=steps,kind=kind,listener=listener,ryan_suspicion_before=before_support[listener],ryan_suspicion_after=after,change_pp=100*(after-before_support[listener])))
                if kind=='nominated' and data['target']==1:
                    risk['jerry_later_nominations']+=1
                if kind=='votes' and 1 in (data['context']['president'],data['context']['chancellor']):
                    risk['jerry_later_governments_passed' if data['passed'] else 'jerry_later_governments_rejected']+=1
                if kind=='executed' and data['target']==1:
                    risk['jerry_executed']=True
                if kind=='dialogue' and event['actors']==[1] and data.get('intent') in ('agreement','proposal','recommendation'):
                    risk['jerry_later_support_actions']+=1
            max_suspicion=max(max_suspicion,models.marginal(agents[4].mind.posterior,1))
            exposed=exposed or any(models.exposed(agents[s].mind.posterior,1) for s in liberals if s!=0)
            steps+=1
    except Exception as exc:
        error=f'{type(exc).__name__}: {exc}'
    commands=game.commands[command_start:]
    return dict(sample_seed=sample_seed,completed=game.winner is not None,error=error,
        winner=game.winner,reason=game.reason,actions=steps,seconds=perf_counter()-start,
        final_red=game.policies['R'],final_blue=game.policies['B'],
        max_kristof_suspicion_of_jerry=max_suspicion,
        jerry_ever_exposed_to_liberal_outsider=exposed,
        final_daniel_credibility_of_jerry=store.row(0).rating(1),
        final_kristof_credibility_of_jerry=store.row(4).rating(1),
        **risk,initial_remaining_deck=initial_remaining_deck,shuffled_remaining=shuffle_remaining,initial_report_followups=initial_report_followups,execution_decisions=executions,card_decisions=card_decisions,later_nominations=nominations,support_updates=support_updates,vote_decisions=vote_decisions,continuation_commands=commands,
        command_hash=sha256(json.dumps(commands,sort_keys=True).encode()).hexdigest())


def support_probe(checkpoint):
    """Separate cloned intervention, never fed into the six continuation branches."""
    cp=deepcopy(checkpoint)
    before=[models.marginal(a.mind.posterior,2) for a in cp[1]]
    exposed=[models.exposed(a.mind.posterior,1) for a in cp[1]]
    action=next(a for a in cp[0].legal_actions(1) if a.get('intent')=='agreement' and a.get('target')==2)
    ex.step(cp,1,action)
    return [dict(listener=i,ryan_suspicion_before=before[i],ryan_suspicion_after=models.marginal(a.mind.posterior,2),
                 change_pp=100*(models.marginal(a.mind.posterior,2)-before[i]),jerry_exposed_before=exposed[i])
            for i,a in enumerate(cp[1]) if i!=1]


def worker(task):
    checkpoint_path,settings,policy,response,index,seed,max_actions,shuffle_remaining=task
    with use_settings(settings):
        checkpoint=pickle.loads(Path(checkpoint_path).read_bytes())
        result=continue_branch(checkpoint,seed,max_actions,shuffle_remaining)
    return dict(enacted_policy=policy,response=response,sample=index,**result)


def wilson(wins,n,z=1.959963984540054):
    if not n:
        return 0.0,1.0
    p=wins/n; denom=1+z*z/n
    center=(p+z*z/(2*n))/denom
    half=z*math.sqrt(p*(1-p)/n+z*z/(4*n*n))/denom
    return max(0.0,center-half),min(1.0,center+half)


def paired_difference(first,second):
    # Paired discordance counts exploit matching seeds. Bonferroni-adjusted Wilson
    # bounds avoid a misleading zero-width interval when all outcomes match.
    n=len(first)
    plus=sum(a and not b for a,b in zip(first,second))
    minus=sum(b and not a for a,b in zip(first,second))
    plus_ci=wilson(plus,n,2.241402727604947)
    minus_ci=wilson(minus,n,2.241402727604947)
    return dict(paired_samples=n,first_only_wins=plus,second_only_wins=minus,
                win_probability_difference_pp=100*(plus-minus)/n,
                difference_ci_low_pp=100*(plus_ci[0]-minus_ci[1]),
                difference_ci_high_pp=100*(plus_ci[1]-minus_ci[0]))


def reference_strategy(run_dir,settings):
    # Common predecision reference: existing stochastic enactment policy followed
    # by existing mandatory report choice, with Daniel's scripted truthful report.
    with use_settings(settings):
        cp=pickle.loads((run_dir/'checkpoints/before_enactment.pkl').read_bytes())
        view=cp[0].project(1)
        red=models.red_choice(view['role'],view['policies'],ex.policy_parameters())
        selected={}
        for policy in ('R','B'):
            cp=pickle.loads((run_dir/f'checkpoints/{policy}_after_daniel_report.pkl').read_bytes())
            action=cp[1][1].choose(cp[0].project(1))
            selected[policy]='truth' if action.get('received')=='RB' else 'lie'
    return dict(red_probability=red,blue_probability=1-red,reports=selected,
        description='Existing enactment probability and default report policy, conditional on Daniel truthfully reporting RRB/RB. All six values are also compared directly.')


def run_evaluation(run_dir,out_dir,samples=32,seed=20261206,workers=4,max_actions=2000):
    if samples<2 or workers<1 or max_actions<1:
        raise ValueError('Need at least two paired samples, positive workers and action limit.')
    run_dir,out_dir=Path(run_dir).resolve(),Path(out_dir).resolve()
    out_dir.mkdir(parents=True,exist_ok=True)
    (out_dir/'trials').mkdir(exist_ok=True)
    saved=json.loads((run_dir/'resolved_configuration.json').read_text())
    settings=saved['settings']
    shuffle_remaining=saved['config'].get('shuffle_remaining_deck',False)
    inputs={f'{p}_{r}':sha256((run_dir/f'checkpoints/{p}_{r}.pkl').read_bytes()).hexdigest() for p,r in COMBINATIONS}
    sources={p.name:sha256(p.read_bytes()).hexdigest() for p in Path(__file__).parent.glob('*.py')}
    manifest=dict(format_version=1,status='running',created_utc=datetime.now(timezone.utc).isoformat(),
        source_run=str(run_dir),shuffle_remaining_deck=shuffle_remaining,samples_per_combination=samples,seed=seed,workers=workers,max_actions=max_actions,
        checkpoint_hashes=inputs,source_hashes=sources,settings=settings,
        estimand='Fascist-team win probability conditional on fixed roles, forced RRB opening and listener evidence; remaining 9R/5B shuffled per paired seed when shuffle_remaining_deck is true, plus future decisions and reshuffles.',
        q_lambda='Held out of continuations: these are report-choice assumptions, not new actual evidence or a change to future agent scoring weights.',
        pairing='Same future per-agent and deck seeds across six branches; action divergence can consume streams differently.',
        predecision_reference=reference_strategy(run_dir,settings))
    if (out_dir/'manifest.json').exists():
        prior=json.loads((out_dir/'manifest.json').read_text())
        for key in ('source_run','seed','max_actions','checkpoint_hashes','source_hashes','settings','shuffle_remaining_deck'):
            if prior[key]!=manifest[key]:
                raise ValueError(f'Cannot resume with changed {key}; choose a new output folder.')
    ex.write_json(out_dir/'manifest.json',manifest)
    risks=[]
    probes=[]
    with use_settings(settings):
        for policy,response in COMBINATIONS:
            cp=pickle.loads((run_dir/f'checkpoints/{policy}_{response}.pkl').read_bytes())
            risks.append(dict(enacted_policy=policy,response=response,**immediate_risks(cp)))
            probes.extend(dict(enacted_policy=policy,response=response,**r) for r in support_probe(cp))
    ex.write_csv(out_dir/'immediate_risks.csv',risks)
    ex.write_csv(out_dir/'support_probe.csv',probes)
    tasks=[]
    results=[]
    for policy,response in COMBINATIONS:
        for index in range(samples):
            path=out_dir/f'trials/{policy}_{response}_{index:04d}.json'
            if path.exists():
                results.append(json.loads(path.read_text()))
            else:
                tasks.append((str(run_dir/f'checkpoints/{policy}_{response}.pkl'),settings,policy,response,index,seed+index,max_actions,shuffle_remaining))
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futures={pool.submit(worker,task):task for task in tasks}
        for future in as_completed(futures):
            task=futures[future]
            result=future.result()
            results.append(result)
            ex.write_json(out_dir/f"trials/{result['enacted_policy']}_{result['response']}_{result['sample']:04d}.json",result)
            print(f"Completed {len(results)}/{6*samples}: {result['enacted_policy']}/{result['response']} seed {result['sample_seed']} -> {result['winner'] or 'UNRESOLVED'}",flush=True)
    results.sort(key=lambda r:(r['enacted_policy'],r['response'],r['sample']))
    ex.write_csv(out_dir/'rollout_outcomes.csv',[{k:v for k,v in r.items() if k not in ('continuation_commands','support_updates','vote_decisions','initial_report_followups','execution_decisions','later_nominations','card_decisions')} for r in results])
    support_rows=[dict(enacted_policy=r['enacted_policy'],response=r['response'],sample=r['sample'],**event) for r in results for event in r.get('support_updates',[])]
    if support_rows:
        ex.write_csv(out_dir/'support_updates.csv',support_rows)
    for name,field in (('execution_decisions','execution_decisions'),('later_nominations','later_nominations')):
        flat=[dict(enacted_policy=r['enacted_policy'],response=r['response'],sample=r['sample'],**e) for r in results for e in r.get(field,[])]
        if flat:ex.write_csv(out_dir/(name+'.csv'),flat)
    first=[dict(enacted_policy=r['enacted_policy'],response=r['response'],sample=r['sample'],winner=r['winner'],terminal_reason=r['reason'],had_execution=bool(r['execution_decisions']),**(r['execution_decisions'][0] if r['execution_decisions'] else dict(step=None,execution_number=None,round=None,shooter=None,shooter_role=None,target=None,red=None,blue=None,jerry_hitler_probability=None,ryan_hitler_probability=None,target_hitler_probability=None,candidate_hitler_probabilities={},decision_rule=None))) for r in results]
    ex.write_csv(out_dir/'first_executions.csv',first)
    # Preserve the old score grid; append the common win estimates in a separate CSV.
    (out_dir/'source_action_scores.csv').write_bytes((run_dir/'action_scores.csv').read_bytes())
    summary=render_evaluation(out_dir)
    manifest['status']='complete' if summary['unresolved_trials']==0 else 'complete_with_unresolved_trials'
    manifest['finished_utc']=datetime.now(timezone.utc).isoformat()
    manifest['output_hashes']={str(p.relative_to(out_dir)):sha256(p.read_bytes()).hexdigest() for p in out_dir.rglob('*') if p.is_file() and p.name!='manifest.json'}
    ex.write_json(out_dir/'manifest.json',manifest)
    return summary


def read_csv(path):
    with Path(path).open(newline='',encoding='utf-8') as f:
        return list(csv.DictReader(f))


def render_evaluation(out_dir):
    out_dir=Path(out_dir)
    manifest=json.loads((out_dir/'manifest.json').read_text())
    rows=read_csv(out_dir/'rollout_outcomes.csv')
    risks={(r['enacted_policy'],r['response']):r for r in read_csv(out_dir/'immediate_risks.csv')}
    groups=defaultdict(list)
    for row in rows:
        groups[row['enacted_policy'],row['response']].append(row)
    estimates=[]
    unresolved=sum(r['completed']!='True' for r in rows)
    reference=manifest['predecision_reference']
    for policy,response in COMBINATIONS:
        trials=groups[policy,response]
        completed=[r for r in trials if r['completed']=='True']
        wins=sum(r['winner']=='F' for r in completed)
        n=len(trials); missing=n-len(completed)
        lo,hi=wilson(wins,len(completed))
        estimate=dict(enacted_policy=policy,response=response,samples=n,completed=len(completed),unresolved=missing,
            fascist_wins=wins,fascist_win_probability=wins/n if not missing else '',
            ci_low=lo if not missing else '',ci_high=hi if not missing else '',
            censoring_lower_bound=wins/n,censoring_upper_bound=(wins+missing)/n)
        for flag in ('jerry_executed','jerry_ever_exposed_to_liberal_outsider'):
            estimate[flag+'_rate']=sum(r[flag]=='True' for r in completed)/len(completed) if completed else ''
        for key in ('jerry_later_nominations','jerry_later_governments_passed','jerry_later_governments_rejected','jerry_later_support_actions','ryan_later_nominations','ryan_later_governments_passed','ryan_later_governments_rejected'):
            estimate['mean_'+key]=sum(float(r.get(key,0)) for r in completed)/len(completed) if completed else ''
        estimate.update({'win_reason_'+reason:sum(r['reason']==reason for r in completed)/n for reason in ('six_red','five_blue','hitler_elected','hitler_executed')})
        estimates.append(estimate)
    by_key={(r['enacted_policy'],r['response']):r for r in estimates}
    reference_value=(reference['red_probability']*by_key['R',reference['reports']['R']]['fascist_win_probability']+
                     reference['blue_probability']*by_key['B',reference['reports']['B']]['fascist_win_probability']) if not unresolved else None
    pairs=[]
    if not unresolved:
        for first,second in combinations(COMBINATIONS,2):
            a={int(r['sample']):r['winner']=='F' for r in groups[first]}
            b={int(r['sample']):r['winner']=='F' for r in groups[second]}
            assert a.keys()==b.keys()
            paired=paired_difference([a[i] for i in sorted(a)],[b[i] for i in sorted(a)])
            pairs.append(dict(first='/'.join(first),second='/'.join(second),**paired))
        for row in estimates:
            row['change_from_predecision_reference_pp']=100*(row['fascist_win_probability']-reference_value)
            row['change_from_blue_truth_pp']=100*(row['fascist_win_probability']-by_key['B','truth']['fascist_win_probability'])
    ex.write_csv(out_dir/'team_win_estimates.csv',estimates)
    if pairs:
        ex.write_csv(out_dir/'paired_comparisons.csv',pairs)
    augmented=[]
    for row in read_csv(out_dir/'source_action_scores.csv'):
        estimate=by_key[row['enacted_policy'],row['response']]
        augmented.append(dict(row,estimated_fascist_team_win_probability=estimate['fascist_win_probability'],
                              win_probability_ci_low=estimate['ci_low'],win_probability_ci_high=estimate['ci_high']))
    ex.write_csv(out_dir/'action_scores_with_team_win.csv',augmented)
    primary=next((p for p in pairs if p['first']=='R/lie' and p['second']=='B/truth'),None)
    ranking=sorted(estimates,key=lambda r:-r['fascist_win_probability']) if not unresolved else []
    summary=dict(samples_per_combination=manifest['samples_per_combination'],total_trials=len(rows),unresolved_trials=unresolved,
        estimated_predecision_reference_win_probability=reference_value,predecision_reference=reference,
        estimates=estimates,ranking=[f"{r['enacted_policy']}/{r['response']}" for r in ranking],
        primary_red_lie_vs_blue_truth=primary,
        limitations=['Fixed roles and forced opening; remaining-deck randomization is controlled by the manifest, not a sample over roles.',
            'Confidence intervals quantify Monte Carlo sampling uncertainty, not uncertainty in behavior assumptions.',
            'Future agents retain the existing strategy, exposure, association, credibility and +20pp silence models.',
            'No q/lambda-dependent actual evidence or future policy changes.',
            'Political risk rates are diagnostics, not a causal decomposition of win probability.',
            'Hypothetical ticket approval ignores current term limits and future dialogue; it is not nomination probability.'])
    ex.write_json(out_dir/'summary.json',summary)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,ax=plt.subplots(figsize=(9,5),layout='constrained')
    for i,row in enumerate(estimates):
        if row['fascist_win_probability']=='':
            continue
        mean=100*row['fascist_win_probability'];lo=100*row['ci_low'];hi=100*row['ci_high']
        ax.errorbar(i,mean,yerr=[[mean-lo],[hi-mean]],fmt='o',capsize=5,color='#c85d37' if row['enacted_policy']=='R' else '#287aaf')
    ax.set(xticks=range(6),xticklabels=[f"{'Red' if p=='R' else 'Blue'}\n{r.title()}" for p,r in COMBINATIONS],
           ylabel='Estimated fascist-team win probability (%)',ylim=(-2,102),title='All six actions on a common full-game objective')
    if reference_value is not None:
        ax.axhline(100*reference_value,color='#666666',linestyle='--',label='Current predecision strategy reference')
        fig.legend(loc='outside upper center')
    ax.text(.5,-.2,f"{manifest['samples_per_combination']} matched continuation seeds per action; 95% Wilson intervals",transform=ax.transAxes,ha='center')
    for ext in ('pdf','png'):
        fig.savefig(out_dir/f'team_win_comparison.{ext}',dpi=180)
    plt.close(fig)
    return summary
