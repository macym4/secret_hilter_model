"""Controlled disputed-hand experiment; does not change ordinary agent policy."""
import argparse
from copy import deepcopy
import csv
from datetime import datetime, timezone
from hashlib import sha256
import json
import math
from pathlib import Path
import platform

from agents import BaselineAgent, policy_parameters
from credibility import CredibilityStore, claim_id
from game import Game
from memo_models import forecast_claim
from models import marginal
from replay import capture_settings, use_settings

RESPONSES = ('truth', 'lie', 'silence')
NAMES = ('Daniel', 'Jerry', 'Ryan', 'Keegan', 'Kristof', 'Hanem')
LISTENERS = tuple(n for n in NAMES if n != 'Jerry')
SOURCE = 'R1-hand'
SETUP_NOTE = ('Initial-report trial: checkpoint after Daniel reports RRB/RB, before Jerry makes '
              'any hand claim. All five credibility ratings of Jerry start at 0.6. '
              'For the silence branch only, the experiment waives Jerry\'s pending mandatory '
              'report before applying normal silence processing. No accusation is pending; '
              'silence receives no accused-silence penalty. Ordinary game rules are unchanged. '
              'Kristof has no actual hand access. '
              'Forecast trust and effective report counts are explicit speaker estimates, '
              'not copied from actual listeners. Personality is off.')


def setup_note(config):
    if config.get('contextual_silence'):
        return 'Forced opening RRB/pass RB. Six setup conversational passes are neutral. Initial report refusal and dodging a pending question add 20pp suspicion; Jerry cannot report the declined hand again during that discussion. Remaining 9R/5B is shuffled identically across six branches within each continuation seed when configured. Hitler checks remain mandatory truthful.'
    if config.get('silence_suspicion_increment', 0):
        return (SETUP_NOTE + ' Uniform silence is enabled: every deliberate silence adds '
                f"{100*config['silence_suspicion_increment']:g} percentage points to uncertain listeners' "
                'fascist suspicion, including the six setup silences. It replaces the accusation penalty; '
                'verified role facts and credibility remain unchanged.')
    return SETUP_NOTE


def validate_config(config):
    increment = config.get('silence_suspicion_increment', 0)
    if not isinstance(increment, (int, float)) or isinstance(increment, bool) or not math.isfinite(increment) or not 0 <= increment <= 1:
        raise ValueError('silence_suspicion_increment must be a finite probability increment.')
    if not isinstance(config.get('exposure_model', False), bool):
        raise ValueError('exposure_model must be a boolean.')
    for key in ('q_values', 'lambda_values'):
        values = config[key]
        if not values or len(values) != len(set(values)) or any(
                not isinstance(v, (int, float)) or not math.isfinite(v) or not 0 <= v <= 1 for v in values):
            raise ValueError(f'{key} must contain distinct finite values in [0, 1].')
    if sorted(config['tie_break']) != sorted(RESPONSES):
        raise ValueError('tie_break must be a permutation of the three responses.')
    for response in RESPONSES:
        cost = config['response_costs'][response]
        if not math.isfinite(cost) or cost < 0:
            raise ValueError('Response costs must be finite and nonnegative.')
    for name, assumptions in config.get('listener_assumptions', {}).items():
        if name not in LISTENERS or set(assumptions) - {'trust_in_president', 'trust_in_speaker', 'chance_saw_hand'}:
            raise ValueError('Unknown listener or assumption.')
        if name == 'Kristof' and 'chance_saw_hand' in assumptions:
            raise ValueError('Kristof access is controlled by q, not listener_assumptions.')
        if any(not math.isfinite(v) or not 0 <= v <= 1 for v in assumptions.values()):
            raise ValueError('Listener assumptions must be probabilities.')


def step(checkpoint, seat, action):
    enabled = getattr(checkpoint[1][0], 'experiment_exposure_model', False)
    increment = getattr(checkpoint[1][0], 'experiment_silence_increment', 0.0)
    with use_settings({'agents': {'EXPOSURE_MODEL': enabled, 'SILENCE_SUSPICION_INCREMENT': float(increment), 'CONTEXTUAL_SILENCE':getattr(checkpoint[1][0],'experiment_contextual_silence',False), 'OUTCOME_CARDS':getattr(checkpoint[1][0],'experiment_outcome_cards',False)}}):
        return _step(checkpoint, seat, action)


def _step(checkpoint, seat, action):
    game, agents, _ = checkpoint
    if action not in game.legal_actions(seat):
        raise ValueError(f'Illegal scripted action: {action}')
    game.apply(seat, action)
    for s, agent in enumerate(agents):
        agent.observe(game.project(s))


def response_action(response, enacted_policy="R"):
    if response == 'silence':
        return dict(type='say', intent='silence')
    return dict(type='say', intent='hand_report', source=SOURCE,
                received='RB' if response == 'truth' else enacted_policy*2)


def build_checkpoint(config, personality='off', before_enactment=False):
    with use_settings({'agents': {'EXPOSURE_MODEL': config.get('exposure_model', False),
                                'SILENCE_SUSPICION_INCREMENT': float(config.get('silence_suspicion_increment', 0)), 'CONTEXTUAL_SILENCE':config.get('contextual_silence',False), 'OUTCOME_CARDS':config.get('outcome_cards',False)}}):
        return _build_checkpoint(config, personality, before_enactment)


def _build_checkpoint(config, personality='off', before_enactment=False):
    if personality != 'off':
        raise ValueError('Only personality off is implemented by the baseline engine.')
    game = Game(6, seed=config.get('seed', 38), president=0,
                roles=['L', 'F', 'H', 'L', 'L', 'L'],
                deck=list('RRB') + ['R']*9 + ['B']*5, seat_to_player=list(NAMES), contextual_silence=config.get('contextual_silence',False))
    game.contextual_silence=config.get('contextual_silence',False)
    store = CredibilityStore(6)
    agents = [BaselineAgent(config.get('seed', 38)*6+s, store.row(s)) for s in range(6)]
    for agent in agents:
        agent.experiment_outcome_cards=config.get('outcome_cards',False)
        agent.experiment_contextual_silence=config.get('contextual_silence',False)
        agent.experiment_exposure_model = config.get('exposure_model', False)
        agent.experiment_silence_increment = config.get('silence_suspicion_increment', 0.0)
    checkpoint = game, agents, store
    for s, agent in enumerate(agents):
        agent.observe(game.project(s))
    step(checkpoint, 0, dict(type='nominate', target=1))
    for s in range(6):
        step(checkpoint, s, dict(type='say', intent='silence'))
    for s in range(6):
        step(checkpoint, s, dict(type='vote', yes=True))
    step(checkpoint, 0, dict(type='discard', card='R'))
    if before_enactment:
        return checkpoint
    step(checkpoint, 1, dict(type='enact', card='R'))
    report = dict(type='say', intent='hand_report', source=SOURCE, drawn='RRB', passed='RB')
    step(checkpoint, 0, report)
    assert game.required_reports == [(1, SOURCE)]
    assert 1 not in game.pending_accusations
    assert all(row.rating(1) == .6 for s, row in store.rows.items() if s != 1)
    assert SOURCE not in game.project(4)['private'].get('observations', {})
    for response in RESPONSES:
        action = response_action(response)
        assert (action in game.legal_actions(1)) == (response != 'silence')
        if response != 'silence':
            identity = claim_id(1, action)
            assert not any(e['data'].get('claim_id') == identity for e in game.events)
            assert all(identity not in row.checked for row in store.rows.values())
    return checkpoint


def restore_checkpoint(checkpoint):
    # Copy together to preserve each agent's alias to its actual credibility row.
    return deepcopy(checkpoint)


def measure_listeners(checkpoint):
    game, agents, store = checkpoint
    posterior = agents[4].mind.posterior
    return dict(kristof_suspicion_of_jerry=marginal(posterior, 1),
                kristof_suspicion_of_daniel=marginal(posterior, 0),
                kristof_exactly_one_fascist=sum(w for r, w in posterior.items()
                                               if (r[0] != 'L') != (r[1] != 'L')),
                credibility_of_jerry={NAMES[s]: store.row(s).rating(1) for s in range(6) if s != 1})


def run_scripted_response(branch, response, enacted_policy="R"):
    if response not in RESPONSES:
        raise ValueError('Unknown experiment response.')
    game = branch[0]
    if response == 'silence' and getattr(game,'contextual_silence',False):
        step(branch,1,dict(type='say',intent='silence',source=SOURCE))
        return
    if response == 'silence':
        # Narrow intervention on this copied branch, not a global rule change.
        # Waive the required report; use normal engine dialogue and belief updates.
        if game.required_reports != [(1, SOURCE)] or 1 in game.pending_accusations:
            raise ValueError('Silence intervention requires the initial-report checkpoint.')
        game.required_reports.pop(0)
    step(branch, 1, response_action(response, enacted_policy))


def forecast_as_jerry(checkpoint, response, kristof_can_verify, config, enacted_policy="R"):
    game, agents, _ = checkpoint
    jerry = agents[1]
    view = jerry.public_mind.public_view(game.project(1))
    context = jerry.mind.draws[SOURCE]['context']
    forecasts = {}
    settings = dict(policy_parameters(), outcome_cards=config.get('outcome_cards',False), contextual_silence=config.get('contextual_silence',False), exposure_model=config.get('exposure_model', False),
                    silence_suspicion_increment=config.get('silence_suspicion_increment', 0.0))
    for seat, name in enumerate(NAMES):
        if seat == 1:
            continue
        assumptions = config.get('listener_assumptions', {}).get(name, {})
        access = float(kristof_can_verify) if seat == 4 else assumptions.get('chance_saw_hand', float(seat == 0))
        forecasts[name] = forecast_claim(response,
            assumptions.get('trust_in_president', .6), assumptions.get('trust_in_speaker', .6), access,
            dict(view=view, public_model=jerry.public_mind, settings=settings,
                 teammate_probabilities={s: marginal(jerry.mind.posterior, s) for s in range(6) if s != 1},
                 president=0, chancellor=1, listener=seat, source=SOURCE,
                 actual_received=jerry.mind.private_observations[SOURCE]['received'],
                 lie_received=enacted_policy*2,
                 epoch=context['deck_epoch'], position=context['draw_position'],
                 accused=1 in game.pending_accusations, already_verified=False))
    k = forecasts['Kristof']
    return dict(kristof_suspicion_of_jerry=k['suspicion_jerry'],
                kristof_suspicion_of_daniel=k['suspicion_daniel'],
                kristof_exactly_one_fascist=k['exactly_one_fascist'],
                credibility_of_jerry={name: f['credibility_jerry'] for name, f in forecasts.items()},
                **({key: sum(f[key] for f in forecasts.values())/5
                    for key in ('office_access', 'team_association_damage')} if settings['exposure_model'] else {}))


def mix_forecasts(unverified, verified, verification_probability):
    q = verification_probability
    return {key: ({n: (1-q)*value[n]+q*verified[key][n] for n in value}
                  if isinstance(value, dict) else (1-q)*value+q*verified[key])
            for key, value in unverified.items()}


def select_response(scores, tie_break):
    return max(tie_break, key=scores.__getitem__)


def score_grid(config, conditional):
    rows = []
    for q in config['q_values']:
        expected = {r: mix_forecasts(conditional[r]['unverified'], conditional[r]['verified'], q) for r in RESPONSES}
        for weight in config['lambda_values']:
            setting = []
            for response in RESPONSES:
                forecast = expected[response]
                deltas = {n: forecast['credibility_of_jerry'][n] - expected['silence']['credibility_of_jerry'][n] for n in LISTENERS}
                mean = sum(deltas.values()) / len(LISTENERS)
                cover = .8 * (1 - forecast['kristof_suspicion_of_jerry'])
                blame = .2 * forecast['kristof_suspicion_of_daniel']
                cost = config['response_costs'][response]
                row = dict(q=q, reputation_weight=weight, response=response,
                           score=cover+blame-cost+weight*mean, cover_contribution=cover,
                           blame_contribution=blame, response_cost=cost, reputation_contribution=weight*mean,
                           mean_credibility_delta=mean)
                row.update({k: v for k, v in forecast.items() if k != 'credibility_of_jerry'})
                for name in LISTENERS:
                    row[f'forecast_credibility_{name}'] = forecast['credibility_of_jerry'][name]
                    row[f'credibility_delta_{name}'] = deltas[name]
                if config.get('exposure_model', False):
                    settings = policy_parameters()
                    access_delta = forecast['office_access'] - expected['silence']['office_access']
                    association_delta = forecast['team_association_damage'] - expected['silence']['team_association_damage']
                    row.update(office_access_delta=access_delta, team_association_damage_delta=association_delta,
                               office_access_contribution=settings['office_access_weight']*access_delta,
                               team_association_contribution=-settings['team_association_weight']*association_delta)
                    row['score'] += row['office_access_contribution'] + row['team_association_contribution']
                setting.append(row)
            scores = {r['response']: r['score'] for r in setting}
            choice = select_response(scores, config['tie_break'])
            ranked = sorted(scores.values(), reverse=True)
            for row in setting:
                row.update(selected_action=choice, chosen=row['response'] == choice, winning_margin=ranked[0]-ranked[1])
            rows.extend(setting)
    return rows


def write_csv(path, rows):
    with path.open('w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False)+'\n', encoding='utf-8')


def actual_rows(before, outcomes):
    rows = []
    for response, after in outcomes.items():
        row = dict(response=response, silence_was_accused=after['silence_was_accused'])
        for key in before:
            if key == 'credibility_of_jerry':
                for name in LISTENERS:
                    a, b = before[key][name], after[key][name]
                    row.update({f'actual_before_{name}': a, f'actual_after_{name}': b, f'actual_delta_{name}': b-a})
            else:
                row.update({f'before_{key}': before[key], f'after_{key}': after[key], f'delta_{key}': after[key]-before[key]})
        row['actual_mean_credibility_delta'] = sum(row[f'actual_delta_{n}'] for n in LISTENERS)/5
        rows.append(row)
    return rows


def validate_run(before, outcomes, rows, config):
    assert len(rows) == 3*len(config['q_values'])*len(config['lambda_values'])
    assert sum(r['chosen'] for r in rows) == len(rows)//3
    assert set(outcomes) == set(RESPONSES)
    for r in rows:
        assert math.isclose(r['score'], r['cover_contribution']+r['blame_contribution']-r['response_cost']+r['reputation_contribution']+r.get('office_access_contribution', 0)+r.get('team_association_contribution', 0))
        if r['reputation_weight'] == 0 or r['response'] == 'silence':
            assert r['reputation_contribution'] == 0
    for after in outcomes.values():
        assert after['credibility_of_jerry']['Kristof'] == before['credibility_of_jerry']['Kristof']


def run_experiment(config, personality, out_dir):
    validate_config(config)
    checkpoint = build_checkpoint(config, personality)
    before = measure_listeners(checkpoint)
    outcomes, conditional, audit = {}, {}, {}
    for response in RESPONSES:
        branch = restore_checkpoint(checkpoint)
        run_scripted_response(branch, response)
        outcomes[response] = measure_listeners(branch)
        outcomes[response]['silence_was_accused'] = 'unanswered_accusation' in branch[0].events[-1]['data']
        audit[response] = dict(command=branch[0].commands[-1], credibility=branch[2].snapshot(),
                               waived_required_report=[1, SOURCE] if response == 'silence' else None)
        conditional[response] = {key: forecast_as_jerry(restore_checkpoint(checkpoint), response, verified, config)
                                 for key, verified in (('unverified', False), ('verified', True))}
    rows = score_grid(config, conditional)
    validate_run(before, outcomes, rows, config)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    write_csv(out_dir/'action_scores.csv', rows)
    write_csv(out_dir/'listener_updates.csv', actual_rows(before, outcomes))
    write_json(out_dir/'results.json', dict(config=config, before=before, actual_outcomes=outcomes,
                                          conditional_forecasts=conditional, setup_note=setup_note(config)))
    write_json(out_dir/'checkpoint.json', dict(game=checkpoint[0].research_snapshot(),
               credibility=checkpoint[2].snapshot(), response_audit=audit))
    hashes = {p.name: sha256(p.read_bytes()).hexdigest() for p in Path(__file__).parent.glob('*.py')}
    write_json(out_dir/'manifest.json', dict(format_version=1, created_utc=datetime.now(timezone.utc).isoformat(),
        config=config, personality=personality, python=platform.python_version(), settings={**capture_settings(), 'agents': {**capture_settings()['agents'], 'EXPOSURE_MODEL':config.get('exposure_model',False), 'SILENCE_SUSPICION_INCREMENT':float(config.get('silence_suspicion_increment',0))}},
        code_hashes=hashes, code_version=sha256(json.dumps(hashes, sort_keys=True).encode()).hexdigest(),
        settings_count=len(rows)//3, action_score_rows=len(rows), actual_branch_count=3,
        actual_kristof_can_verify=False, setup_note=setup_note(config),
        output_paths={name: str((out_dir/name).resolve()) for name in (
            'action_scores.csv', 'listener_updates.csv', 'results.json', 'checkpoint.json', 'manifest.json',
            'strategy_map.pdf', 'strategy_map.png', 'listener_updates.tex', 'score_comparison.pdf',
            'score_comparison.png', 'summary.json', 'summary.txt')}))
    return render_outputs(out_dir)


def render_outputs(out_dir):
    # Render depends only on saved data, not on rebuilding the experiment.
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap, BoundaryNorm
    from matplotlib.patches import Patch
    import numpy as np

    out_dir = Path(out_dir)
    saved = json.loads((out_dir/'results.json').read_text(encoding='utf-8'))
    with (out_dir/'action_scores.csv').open(encoding='utf-8', newline='') as stream:
        rows = list(csv.DictReader(stream))
    groups = {}
    for row in rows:
        groups.setdefault((float(row['q']), float(row['reputation_weight'])), []).append(row)
    qs = sorted({q for q, _ in groups})
    weights = sorted({w for _, w in groups})
    chosen = {key: rs[0]['selected_action'] for key, rs in groups.items()}
    switches = []
    for i, q in enumerate(qs):
        for j, w in enumerate(weights):
            for other in ([(qs[i+1], w)] if i+1 < len(qs) else []) + ([(q, weights[j+1])] if j+1 < len(weights) else []):
                if chosen[q, w] != chosen[other]:
                    switches.append(((q, w), other))
    minimum = min(groups, key=lambda k: float(groups[k][0]['winning_margin']))
    summary = dict(settings_count=len(groups), action_score_rows=len(rows),
                   selected_counts={r: sum(c == r for c in chosen.values()) for r in RESPONSES},
                   neighboring_switch_count=len(switches), smallest_winning_margin=float(groups[minimum][0]['winning_margin']),
                   smallest_margin_setting=dict(q=minimum[0], reputation_weight=minimum[1]),
                   comparison_settings=switches[0] if switches else [minimum], setup_note=saved['setup_note'])
    colors = ['#287a56', '#cc6633', '#627aaf']
    fig, ax = plt.subplots(figsize=(7.2, 5.2), layout='constrained')
    z = np.array([[RESPONSES.index(chosen[q, w]) for q in qs] for w in weights])
    ax.pcolormesh(qs, weights, z, shading='nearest', cmap=ListedColormap(colors), norm=BoundaryNorm([-.5,.5,1.5,2.5],3))
    ax.set(xlabel='Estimated probability Kristof can verify (q)', ylabel='Weight on mean future credibility',
           title='Disputed-hand response: five-listener credibility', xticks=qs)
    ax.legend(handles=[Patch(color=c, label=r.title()) for c, r in zip(colors, RESPONSES)], loc='upper center', bbox_to_anchor=(.5, -.16), ncol=3)
    for extension in ('pdf', 'png'):
        fig.savefig(out_dir/f'strategy_map.{extension}', dpi=180)
    plt.close(fig)
    points = switches[0] if switches else [minimum]
    fig, axes = plt.subplots(1, len(points), figsize=(6.2*len(points), 4.4), squeeze=False, sharey=True, layout='constrained')
    for ax, key in zip(axes[0], points):
        by_action = {r['response']: r for r in groups[key]}
        bars = ax.bar(RESPONSES, [float(by_action[r]['score']) for r in RESPONSES], color=colors)
        ax.bar_label(bars, fmt='%.5f', padding=3)
        ax.margins(y=.15)
        ax.set(ylabel='Score (cover + blame - cost + reputation)',
               title=f'q = {key[0]:.2f}, credibility weight = {key[1]:.2f}\nSelected: {chosen[key]}')
    fig.suptitle('Neighboring settings where the choice switches' if switches else 'Smallest winning margin (no choice switches)')
    for extension in ('pdf', 'png'):
        fig.savefig(out_dir/f'score_comparison.{extension}', dpi=180)
    plt.close(fig)
    updates = actual_rows(saved['before'], saved['actual_outcomes'])
    tex = ['% Actual credibility changes, percentage points; not Jerry\'s forecasts.',
           '\\begin{tabular}{lrrrrrr}', '\\hline',
           'Response & ' + ' & '.join(LISTENERS) + ' & Mean \\\\', '\\hline']
    for row in updates:
        tex.append(row['response'].title()+' & '+' & '.join(f'{100*row[f"actual_delta_{n}"]:.2f}' for n in LISTENERS)
                   +f' & {100*row["actual_mean_credibility_delta"]:.2f} '+r'\\')
    tex += ['\\hline', '\\end{tabular}']
    (out_dir/'listener_updates.tex').write_text('\n'.join(tex)+'\n', encoding='utf-8')
    write_json(out_dir/'summary.json', summary)
    (out_dir/'summary.txt').write_text(
        f'{len(groups)} settings; {len(rows)} action-score rows; 3 actual branches.\n'
        f'Selected actions: {summary["selected_counts"]}\n'
        f'Neighboring choice switches: {len(switches)}\n'
        f'Smallest winning margin: {summary["smallest_winning_margin"]:.12g} at q={minimum[0]}, lambda={minimum[1]}.\n'
        'Reputation is the equal-weight mean across all five listeners, relative to expected silence at the same q.\n'
        'Actual listener changes are measured relative to the checkpoint. All probabilities use the 0-1 scale; the TeX table uses percentage points.\n'
        +saved['setup_note']+'\n', encoding='utf-8')
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    run = commands.add_parser('run')
    run.add_argument('--config', required=True, type=Path)
    run.add_argument('--personality', choices=['off'], default='off')
    run.add_argument('--out', required=True, type=Path)
    render = commands.add_parser('render')
    render.add_argument('--run-dir', required=True, type=Path)
    two = commands.add_parser('run-2x3')
    two.add_argument('--config', type=Path, default=Path(__file__).parent/'experiments/disputed_hand_outcome_cards.json')
    two.add_argument('--personality', choices=['off'], default='off')
    two.add_argument('--out', type=Path, default=Path('results/disputed_hand_2x3_experiment/outcome_card_selection/experiment'))
    redraw = commands.add_parser('render-2x3')
    redraw.add_argument('--run-dir', required=True, type=Path)
    evaluate = commands.add_parser('evaluate-2x3')
    evaluate.add_argument('--run-dir', type=Path, default=Path('results/disputed_hand_2x3_experiment/outcome_card_selection/experiment'))
    evaluate.add_argument('--out', type=Path, default=Path('results/disputed_hand_2x3_experiment/outcome_card_selection/team_win_probability'))
    evaluate.add_argument('--samples', type=int, default=32)
    evaluate.add_argument('--seed', type=int, default=20261206)
    evaluate.add_argument('--workers', type=int, default=4)
    evaluate.add_argument('--max-actions', type=int, default=2000)
    evaluation_render = commands.add_parser('render-team-win')
    evaluation_render.add_argument('--run-dir', required=True, type=Path)
    args = parser.parse_args()
    if args.command in ('evaluate-2x3', 'render-team-win'):
        from team_win_experiment import run_evaluation, render_evaluation
        result = (run_evaluation(args.run_dir, args.out, args.samples, args.seed, args.workers, args.max_actions)
                  if args.command == 'evaluate-2x3' else render_evaluation(args.run_dir))
        print(json.dumps(result, indent=2))
        return
    if args.command in ('run-2x3', 'render-2x3'):
        from experiment_2x3 import run_experiment as run_two, render_outputs as render_two
        result = (run_two(json.loads(args.config.read_text()), args.personality, args.out)
                  if args.command == 'run-2x3' else render_two(args.run_dir))
        print(json.dumps(result, indent=2))
        return
    summary = (run_experiment(json.loads(args.config.read_text(encoding='utf-8')), args.personality, args.out)
               if args.command == 'run' else render_outputs(args.run_dir))
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
