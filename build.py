"""
Offline pipeline: class profiles and disambiguation rules.

    # Step 1     sample up to m documents per leaf class and write the profiles (bottom-up)
    python build.py desc     --dataset wos --model gpt-5.4-mini --sample_n 10 --seed 42
    # Steps 2+3  classify the sample with the profiles, measure directional confusions,
    #            and write one rule per confused pair
    python build.py criteria --dataset wos --model gpt-5.4-mini --method topdown_beamsearch --sample_n 10 --seed 42
    # or both
    python build.py all      --dataset wos --model gpt-5.4-mini --method topdown_beamsearch --sample_n 10 --seed 42

Artifacts go to dataset/{dataset}/generated/n{sample_n}_seed{seed}/.
"""

import argparse
import asyncio

from config import DEFAULT_BEAM_SIZE


def build_parser():
    parser = argparse.ArgumentParser(description='Offline pipeline (class profiles + disambiguation rules).')
    sub = parser.add_subparsers(dest='cmd', required=True)
    for name, help_ in [('desc', 'Build class profiles (Step 1)'),
                        ('criteria', 'Measure confusions and build disambiguation rules (Steps 2+3)'),
                        ('all', 'desc, then criteria')]:
        p = sub.add_parser(name, help=help_)
        p.add_argument('--dataset', required=True, choices=['wos', 'amazon', 'dbpedia'])
        p.add_argument('--model', required=True,
                       help='OpenAI model id, or vllm/<model> for a vLLM server (VLLM_BASE_URL)')
        p.add_argument('--sample_n', type=int, default=10, help='Max documents per leaf class (m)')
        p.add_argument('--seed', type=int, default=42, help='Sampling and decoding seed')
        p.add_argument('--concurrency', type=int, default=20)
        if name != 'desc':
            p.add_argument('--method', default='topdown_beamsearch', choices=['all_in_one', 'topdown_beamsearch'],
                           help='Inference method whose confusions are measured in Step 2')
            p.add_argument('--beam_size', type=int, default=DEFAULT_BEAM_SIZE)
    return parser


async def main():
    args = build_parser().parse_args()
    args.gen_tag = f"n{args.sample_n}_seed{args.seed}"
    print(f"\n  Gen tag: {args.gen_tag}")
    if args.cmd in ('desc', 'all'):
        from src.build.short_profile import main as build_profiles
        await build_profiles(args)
    if args.cmd in ('criteria', 'all'):
        from src.build.criteria import main as build_rules
        await build_rules(args)


if __name__ == '__main__':
    asyncio.run(main())
