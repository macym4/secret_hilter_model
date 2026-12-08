"""Save reproducible research runs separately from the public event log."""

from contextlib import contextmanager
from copy import deepcopy
from hashlib import sha256
from pathlib import Path
import json

FORMAT_VERSION = 2


def _modules():
    import agents, beliefs, credibility, memo_models, game
    return (agents, beliefs, credibility, memo_models, game)


def capture_settings():
    return {m.__name__: {k: deepcopy(v) for k, v in vars(m).items()
                        if k.isupper() and isinstance(v, (int, float, str, bool))}
            for m in _modules()}


@contextmanager
def use_settings(settings):
    previous = capture_settings()
    try:
        for module in _modules():
            for key, value in settings.get(module.__name__, {}).items():
                if key not in previous[module.__name__] or type(value) is not type(previous[module.__name__][key]):
                    raise ValueError('Unsupported saved setting: ' + key)
                setattr(module, key, value)
        yield
    finally:
        for module in _modules():
            for key, value in previous[module.__name__].items():
                setattr(module, key, value)


def save_research(path, game, credibility, settings, assumptions):
    # this explicitly requested research file contains secrets. it is never an agent input
    data = dict(format_version=FORMAT_VERSION, settings=settings, memo_assumptions=assumptions,
                agent_seeds=[game.seed*game.n+s for s in range(game.n)],
                code_hashes={p.name: sha256(p.read_bytes()).hexdigest()
                             for p in Path(__file__).parent.glob('*.py')},
                game=game.research_snapshot(), credibility=credibility.snapshot(),
                result=game.project())
    Path(path).write_text(json.dumps(data, indent=2)+'\n', encoding='utf-8')


def replay_research(path):
    from game import Game
    data = json.loads(Path(path).read_text(encoding='utf-8'))
    if data.get('format_version') not in (1, FORMAT_VERSION):
        raise ValueError('Unsupported research replay version.')
    with use_settings(data['settings']):
        if data['format_version'] == 1:
            # old actions had immediate Hitler checks and fixed seating. replay their original rules
            import legacy_game_v1
            from players import PLAYERS
            old_limit = legacy_game_v1.MAX_DISCUSSION_DIALOGUES
            try:
                legacy_game_v1.MAX_DISCUSSION_DIALOGUES = data['settings'].get('game', {}).get('MAX_DISCUSSION_DIALOGUES', old_limit)
                old = legacy_game_v1.Game(**data['game']['initial'])
                for command in data['game']['commands']:
                    old.apply(command['seat'], command['action'])
                result = old.project()
                if json.loads(json.dumps(result)) != data['result']:
                    raise ValueError('Legacy replay differs from its recorded result.')
                result['seat_to_player'] = list(PLAYERS[:old.n])
                return result
            finally:
                legacy_game_v1.MAX_DISCUSSION_DIALOGUES = old_limit
        game = Game(**data['game']['initial'])
        # recorded choices reproduce the game even if agent preferences have since changed
        for command in data['game']['commands']:
            game.apply(command['seat'], command['action'])
        result = game.project()
        if json.loads(json.dumps(result)) != data['result']:
            raise ValueError('Replay differs from the recorded result; check rules/code version.')
        return result
