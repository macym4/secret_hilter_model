"""Optional private debugger recording. This data is never passed to another agent."""
from copy import deepcopy
from pathlib import Path
from random import Random
import json

TRACE_VERSION = 1


class TraceRandom(Random):
    # overriding BOTH methods preserves Random's normal getrandbits-based choice algorithm
    # record actual draws as they happen; do not sample again to explain a previous choice
    def __init__(self, seed):
        super().__init__(seed)
        self.recording = False
        self.draws = []

    def random(self):
        value = super().random()
        if self.recording:
            self.draws.append(dict(method='random', value=value))
        return value

    def getrandbits(self, k):
        value = super().getrandbits(k)
        if self.recording:
            self.draws.append(dict(method='getrandbits', bits=k, value=value))
        return value


def compact_view(view):
    # the event history is saved separately. keep the exact authorized facts at this boundary
    return deepcopy({k: v for k, v in view.items() if k not in ('events', 'legal_actions')})


def mind_snapshot(agent, view):
    mind = agent.mind
    n = view['players']
    worlds = [dict(roles=list(r), probability=w) for r, w in mind.posterior.items()]
    return dict(view=compact_view(view),
                fascist=[sum(w for r, w in mind.posterior.items() if r[s] != 'L') for s in range(n)],
                hitler=[sum(w for r, w in mind.posterior.items() if r[s] == 'H') for s in range(n)],
                joint=worlds, credibility=[mind.credibility.rating(s) for s in range(n)],
                credibility_checks=deepcopy(mind.credibility.checked),
                factor_ids=[repr(k) for k in mind.factors],
                table_opinions=deepcopy(mind.table_opinions))


class DecisionRecorder:
    def __init__(self, game, agents, settings, assumptions):
        self.data = dict(trace_version=TRACE_VERSION, private=True, seed=game.seed,
                         seat_to_player=list(game.seat_to_player), settings=deepcopy(settings),
                         memo_assumptions=deepcopy(assumptions), frames=[], actions=[],
                         labels=dict(ground_truth='Engine ground truth', player_belief='Player belief',
                                     speaker_forecast='Speaker forecast'))
        self.capture(game, agents)

    def capture(self, game, agents):
        public = game.project()
        public.pop('events')
        public.pop('legal_actions')
        self.data['frames'].append(dict(public=public,
            players=[mind_snapshot(agent, game.project(s)) for s, agent in enumerate(agents)],
            ground_truth=dict(roles=list(game.roles), deck=list(game.deck),
                              discards=list(game.discards), hand=list(game.hand))))

    def after_action(self, game, agents, seat, action, event_offset, actor_view):
        before = len(self.data['frames'])-1
        self.capture(game, agents)
        # source context identifies the officials in an older hand, not whoever holds office now
        source = action.get('source')
        record = agents[seat].mind.draws.get(source, {})
        context = record.get('context', actor_view)
        self.data['actions'].append(dict(index=len(self.data['actions']), actor=seat,
            round=actor_view['round'], phase=actor_view['phase'], before=before, after=before+1,
            action=deepcopy(action), decision=deepcopy(agents[seat].decision_trace),
            legal_actions=deepcopy(actor_view['legal_actions']),
            pair=[context.get('president'), context.get('chancellor')],
            events=deepcopy(game.events[event_offset:])))

    def save(self, path):
        self.data['complete'] = self.data['frames'][-1]['public']['winner'] is not None
        Path(path).write_text(json.dumps(self.data, separators=(',', ':'), allow_nan=False)+'\n', encoding='utf-8')
