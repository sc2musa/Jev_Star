"""Run Jev or a uniform-random Protoss macro policy against the built-in SC2 AI."""

import argparse
import asyncio
import hashlib
import os
import random
import sys
from datetime import datetime
from pathlib import Path

from .agent.jev_agent import JevClient, load_api_key
from .agent.macro_contract import VERSION
from .agent.random_macro import RandomMacroClient
from .utils.run_logging import RunLog, atomic_json


def positive_float(value):
    number = float(value)
    if not 0 < number < float("inf"):
        raise argparse.ArgumentTypeError("must be finite and positive")
    return number


def nonnegative_float(value):
    number = float(value)
    if not 0 <= number < float("inf"):
        raise argparse.ArgumentTypeError("must be finite and nonnegative")
    return number


def main():
    repo = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--map", default="Altitude LE")
    parser.add_argument("--opponent-race", choices=["Zerg", "Terran", "Protoss", "Random"], default="Zerg")
    parser.add_argument("--difficulty", choices=["VeryEasy", "Easy", "Medium", "MediumHard", "Hard", "Harder", "VeryHard", "CheatVision", "CheatMoney", "CheatInsane"], default="Easy")
    parser.add_argument("--model", default="jev-1.13.0")
    parser.add_argument("--policy", choices=["jev", "random"], default="jev",
                        help="random replaces JEV with uniform sampling, including wait; Astra planning is optional")
    parser.add_argument("--policy-seed", type=int, help="Random-policy RNG seed; defaults to --seed")
    parser.add_argument("--realtime", action=argparse.BooleanOptionalAction, default=True,
                        help="Use --no-realtime to accelerate a local random policy")
    parser.add_argument("--decision-interval", type=positive_float, default=1.0,
                        help="Minimum seconds between choices: wall time in realtime, game time with --no-realtime")
    parser.add_argument("--request-timeout", type=positive_float, default=2.5)
    parser.add_argument("--max-decision-age", type=positive_float, default=4.0, help="Maximum age in both wall and game seconds")
    parser.add_argument("--max-requests", type=int, default=2000)
    parser.add_argument("--game-time-limit", type=positive_float, default=1200, help="Stop after this many game seconds; a time limit is a Tie")
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--sc2-path", type=Path)
    parser.add_argument("--config-file", type=Path, default=repo.parent / "config.md", help="Fallback for api: entry; TYPESAFE_API_KEY takes precedence")
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--planner", choices=["none", "codex", "api"], default="none")
    parser.add_argument("--plan-mode", choices=["constrained", "advisory"], default="constrained",
                        help="constrained applies planner filters; advisory supplies plan context to the selector")
    parser.add_argument("--advisory-posture-hold", type=nonnegative_float, default=20,
                        help="Advisory army-command hold in game seconds; retreat 65 remains available")
    parser.add_argument("--planner-model", default=None,
                        help="Planner model name (default: gpt-6-astra for codex; JEV_PLANNER_MODEL for api)")
    parser.add_argument("--planner-base-url", default=None,
                        help="OpenAI-compatible base URL for --planner api (default: JEV_PLANNER_BASE_URL)")
    parser.add_argument("--planner-max-tokens", type=int, default=None,
                        help="Max output tokens for --planner api (default: JEV_PLANNER_MAX_OUTPUT or 4096)")
    parser.add_argument("--planner-response-format", choices=["json_object", "none"], default=None,
                        help="Response format for --planner api (default: JEV_PLANNER_RESPONSE_FORMAT or json_object)")
    parser.add_argument("--codex-path", type=Path, help="Optional native Codex executable; uses saved Codex login")
    parser.add_argument("--planner-effort", choices=["low", "medium", "high", "xhigh", "max"], default="medium",
                        help="Codex reasoning effort (--planner codex only; use JEV_PLANNER_REASONING_EFFORT for --planner api)")
    parser.add_argument("--planner-interval", type=positive_float, default=60, help="Game seconds between periodic strategic requests")
    parser.add_argument("--planner-execution-window", type=positive_float, default=30, help="Game seconds to execute an accepted plan before ordinary events refresh it")
    parser.add_argument("--planner-min-interval", type=positive_float, default=10, help="Minimum wall seconds between planner requests, including events")
    parser.add_argument("--planner-event-cooldown", type=positive_float, default=30, help="Wall seconds before the same event type can request another update")
    parser.add_argument("--planner-timeout", type=positive_float, default=60, help="Wall seconds before aborting a stalled planner request")
    parser.add_argument("--plan-ttl", type=positive_float, default=180, help="Game seconds a received plan stays valid")
    parser.add_argument("--max-plan-age", type=positive_float, default=60)
    parser.add_argument("--max-planner-requests", type=int, default=80)
    args = parser.parse_args()
    if args.max_requests < 1:
        parser.error("--max-requests must be positive")
    if args.max_planner_requests < 1:
        parser.error("--max-planner-requests must be positive")
    if args.plan_mode == "advisory" and args.planner == "none":
        parser.error("--plan-mode advisory requires --planner codex or api")
    api_planner_config = None
    if args.planner == "api":
        from .agent.api_planner import resolve_api_config
        try:
            api_planner_config = resolve_api_config(
                base_url=args.planner_base_url,
                model=args.planner_model,
                max_output_tokens=args.planner_max_tokens,
                response_format=args.planner_response_format,
            )
        except ValueError as exc:
            parser.error(str(exc))
        args.planner_model = api_planner_config["model"]
        args.planner_base_url = api_planner_config["url"]
        args.planner_max_tokens = api_planner_config["max_output_tokens"]
        args.planner_response_format = api_planner_config["response_format"]
    elif args.planner_model is None:
        args.planner_model = "gpt-6-astra"
    key = None
    if args.policy == "random":
        if args.planner != "none" and not args.realtime:
            parser.error("Strategic planning requires realtime to preserve asynchronous planner timing")
        args.policy_seed = args.seed if args.policy_seed is None else args.policy_seed
        args.model = RandomMacroClient.model
        # Legacy placement helpers use Python's global RNG. Keep it independent
        # from the policy RNG, and record both seeds for this baseline.
        random.seed(args.seed)
    else:
        if not args.realtime:
            parser.error("--no-realtime is currently supported only with --policy random")
        try:
            key = load_api_key(args.config_file)
        except ValueError as exc:
            parser.error(str(exc))
    if args.sc2_path:
        os.environ["SC2PATH"] = str(args.sc2_path.resolve())
    elif not os.environ.get("SC2PATH") and Path(r"C:\game\StarCraft II").is_dir():
        os.environ["SC2PATH"] = r"C:\game\StarCraft II"
    random.seed(args.seed)

    output = args.output_dir or repo / "jev_runs" / datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    output = output.resolve()
    output.mkdir(parents=True, exist_ok=False)  # Never silently overwrite another run.
    excluded_settings = {"config_file"}
    if args.planner != "api":
        excluded_settings.add("planner_base_url")
    settings = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()
                if k not in excluded_settings}
    planner_prefix = "astra" if args.planner == "codex" else "api" if args.planner == "api" else None
    settings.update(player_race="Protoss", output_dir=str(output), macro_contract=VERSION,
                    decision_timebase="wall" if args.realtime else "game", executor_random_seed=args.seed,
                    configuration=(f"{planner_prefix}_{args.plan_mode}_{args.policy}" if planner_prefix else args.policy),
                    decision_model_api_calls=args.policy == "jev", planner_model_api_calls=args.planner != "none",
                    model_api_calls=args.policy == "jev" or args.planner != "none")
    if args.policy == "random":
        settings.update(decision_backend="local_uniform_random",
                        executor_random_seed=args.seed, sampling="uniform_over_legal_actions_including_wait")
    source_dir = Path(__file__).resolve().parent
    sources = [source_dir / name for name in (
        "agent/api_planner.py", "agent/astra_planner.py", "agent/jev_agent.py", "agent/strategic_policy.py",
        "agent/macro_contract.py", "env/bot/Protoss_bot.py", "env/bot/jev_protoss_bot.py",
        "env/bot/hierarchical_protoss_bot.py", "env/bot/macro_execution.py", "env/bot/macro_navigation.py",
        "run_jev.py", "utils/run_logging.py", "utils/sc2_runtime.py", "utils/action_info.py",
        "agent/random_macro.py")]
    atomic_json(output / "source-fingerprints.json", {str(p.relative_to(repo)): hashlib.sha256(p.read_bytes()).hexdigest() for p in sources})
    planner_secret = api_planner_config["api_key"] if api_planner_config else None
    log = RunLog(output, settings, secrets=(key, planner_secret), console=sys.stdout)
    client = planner_client = bot = None
    result_name, status = "interrupted", "interrupted"
    try:
        # Captures legacy prints and SDK stderr, including startup/import failures.
        with log.capture_engine():
            try:
                # --help, report rebuilding and argument checks need no SC2 installation.
                from sc2 import maps
                from sc2.data import Difficulty, Race
                from .utils.sc2_runtime import run_windowed_game
                from sc2.player import Bot, Computer
                from .env.bot.jev_protoss_bot import JevProtossBot

                game_map = maps.get(args.map)
                log("environment", map_path=str(game_map.path), map_sha256=hashlib.sha256(game_map.data).hexdigest(),
                    macro_contract=VERSION)
                client = (RandomMacroClient(args.policy_seed) if args.policy == "random"
                          else JevClient(key, args.model, args.request_timeout))
                if args.planner in ("codex", "api"):
                    from .env.bot.hierarchical_protoss_bot import HierarchicalProtossBot
                    if args.planner == "codex":
                        from .agent.astra_planner import CodexPlannerClient
                        planner_client = CodexPlannerClient(output, args.codex_path, args.planner_model,
                                                            args.planner_timeout, args.planner_effort,
                                                            plan_mode=args.plan_mode)
                    else:
                        from .agent.api_planner import ApiPlannerClient
                        planner_client = ApiPlannerClient(
                            output,
                            base_url=api_planner_config["url"],
                            api_key=api_planner_config["api_key"],
                            model=api_planner_config["model"],
                            timeout=args.planner_timeout,
                            plan_mode=args.plan_mode,
                            max_output_tokens=api_planner_config["max_output_tokens"],
                            response_format=api_planner_config["response_format"],
                            reasoning_effort=api_planner_config["reasoning_effort"],
                            thinking=api_planner_config["thinking"],
                        )
                    bot = HierarchicalProtossBot(client, output, args.decision_interval, args.max_decision_age,
                                                 args.max_requests, planner_client=planner_client, run_log=log,
                                                 planner_interval=args.planner_interval, plan_ttl=args.plan_ttl,
                                                 planner_min_interval=args.planner_min_interval,
                                                 planner_event_cooldown=args.planner_event_cooldown,
                                                 planner_execution_window=args.planner_execution_window,
                                                 max_plan_age=args.max_plan_age, max_planner_requests=args.max_planner_requests,
                                                 plan_mode=args.plan_mode, advisory_posture_hold=args.advisory_posture_hold,
                                                 realtime=args.realtime)
                else:
                    bot = JevProtossBot(client, output, args.decision_interval, args.max_decision_age,
                                       args.max_requests, run_log=log, realtime=args.realtime)
                log.phase = "launching"
                result = run_windowed_game(game_map, [Bot(Race.Protoss, bot),
                                           Computer(Race[args.opponent_race], Difficulty[args.difficulty])],
                                           realtime=args.realtime, game_time_limit=args.game_time_limit,
                                           random_seed=args.seed, save_replay_as=str(output / "game.SC2Replay"),
                                           event_sink=log)
                result_name, status = result.name, "completed"
            except (Exception, KeyboardInterrupt) as exc:
                log.fail(exc)
            finally:
                # The legacy bot imports nest_asyncio; run_game and cleanup share its loop.
                try:
                    if bot is not None:
                        asyncio.run(bot.shutdown(result_name))
                    else:
                        if planner_client is not None:
                            asyncio.run(planner_client.close())
                        if client is not None:
                            asyncio.run(client.close())
                except Exception as exc:
                    log.fail(exc)
        log.finish(status, result_name)
        from .run_report import build_report
        try:
            build_report(output)
        except Exception as exc:
            # Original events/summary remain usable and the report can be rebuilt.
            log("report_error", error=type(exc).__name__)
            log.write_summary(log.summary)
            print(f"Report generation failed; rebuild with run_report. Raw logs: {output}", flush=True)
        else:
            print(f"Report: {output / 'report.html'}", flush=True)
        return 0 if log.status == "completed" else 130 if log.status == "interrupted" else 1
    finally:
        log.close()


if __name__ == "__main__":
    raise SystemExit(main())
