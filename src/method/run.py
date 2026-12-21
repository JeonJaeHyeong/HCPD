"""
src/method/run.py
=================
Entry point for running the classifiers.

  run_ours      – build the right classifier and run it
"""

import os
import asyncio
from tqdm.asyncio import tqdm as atqdm


def run_ours(method, texts, i_start, i_end, cfg, args, checkpoint_path=None):
    """Build the appropriate classifier and run it."""
    from .ours.all_in_one import AllInOneClassifier
    from .ours.topdown import TopDownLLMBeamSearch

    label2desc    = cfg.get("label2desc", {})
    pair2criteria = cfg.get("pair2criteria", {})
    model         = cfg["model"]
    ckpt_every    = getattr(args, "checkpoint_every", 100)
    max_workers   = args.max_workers

    if method == "all_in_one":
        classifier = AllInOneClassifier(cfg=cfg, llm_model=model, label2desc=label2desc,
                                        pair2criteria=pair2criteria,
                                        stage1_cache=cfg.get("stage1_cache"))
        return _run_async(classifier, texts, i_start, i_end, max_workers,
                          checkpoint_path=checkpoint_path, checkpoint_every=ckpt_every)

    elif method == "topdown_beamsearch":
        classifier = TopDownLLMBeamSearch(
            cfg=cfg, llm_model=model, beam_size=args.beam_size,
            label2desc=label2desc, pair2criteria=pair2criteria,
            topk_confusion=getattr(args, "topk_confusion", None),
        )
        last_beam_cache = cfg.get("last_beam_cache")
        if last_beam_cache:
            return _run_async_from_cache(classifier, texts, last_beam_cache,
                                         i_start, i_end, max_workers,
                                         checkpoint_path=checkpoint_path,
                                         checkpoint_every=ckpt_every)
        return _run_async(classifier, texts, i_start, i_end, max_workers,
                          checkpoint_path=checkpoint_path, checkpoint_every=ckpt_every)

    else:
        raise ValueError(f"Unknown method: {method}")


def _run_async_from_cache(classifier, texts, last_beam_cache, i_start, i_end,
                          max_workers=20, checkpoint_path=None, checkpoint_every=100):
    """Run classify_from_cache on a prior profile run's last_beam_paths."""
    async def _gather():
        sem = asyncio.Semaphore(max_workers)
        completed = []
        lock = asyncio.Lock()

        async def _call(i):
            async with sem:
                beam_paths, cached_final = last_beam_cache[i - i_start]
                labels, details = await classifier.classify_from_cache(
                    texts[i], beam_paths, cached_final_path=cached_final,
                    verbose=(i == i_start),
                )
            result = (i, ", ".join(labels), details)
            async with lock:
                completed.append(result)
                if checkpoint_path and len(completed) % checkpoint_every == 0:
                    _write_checkpoint(completed, checkpoint_path)
            return result

        tasks = [_call(i) for i in range(i_start, i_end)]
        results = await atqdm.gather(*tasks, desc="Processing (disambiguation)")
        await classifier.llm.aclose()
        return results

    return _run_loop(_gather, i_start)


def _write_checkpoint(completed, checkpoint_path):
    """Write sorted completed results to checkpoint txt file."""
    os.makedirs(os.path.dirname(checkpoint_path), exist_ok=True)
    sorted_results = sorted(completed, key=lambda x: x[0])
    with open(checkpoint_path, "w", errors="replace") as f:
        for _, pred, _ in sorted_results:
            f.write(pred + "\n")


def _run_async(classifier, texts, i_start, i_end, max_workers=20, checkpoint_path=None, checkpoint_every=100):
    async def _gather():
        sem = asyncio.Semaphore(max_workers)
        completed = []
        lock = asyncio.Lock()

        async def _call(i):
            async with sem:
                labels, details = await classifier.classify(texts[i], sample_idx=i - i_start, verbose=(i == i_start))
            result = (i, ", ".join(labels), details)
            async with lock:
                completed.append(result)
                if checkpoint_path and len(completed) % checkpoint_every == 0:
                    _write_checkpoint(completed, checkpoint_path)
            return result

        tasks = [_call(i) for i in range(i_start, i_end)]
        results = await atqdm.gather(*tasks, desc="Processing")
        await classifier.llm.aclose()
        return results

    return _run_loop(_gather, i_start)


def _run_loop(gather_fn, i_start):
    """Run the async gather, also when called from inside a running loop."""
    try:
        loop = asyncio.get_running_loop()
    except RuntimeError:
        loop = None

    if loop and loop.is_running():
        import concurrent.futures
        with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
            raw = pool.submit(asyncio.run, gather_fn()).result()
    else:
        raw = asyncio.run(gather_fn())

    results = [r if not isinstance(r, Exception) else (i_start, "ERROR", {}) for r in raw]
    results.sort(key=lambda x: x[0])
    return results
