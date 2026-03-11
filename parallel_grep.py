#!/usr/bin/env python3
"""
Parallel Grep with Clean API - Worker encapsulates its own driver thread.

Author: Hassan El Karouni
"""

import os
import time
import subprocess
import threading
from dataclasses import dataclass
from typing import List, Optional, Dict, Any
from queue import Queue
from h_ada_task import ProcessTask, entry


@dataclass
class GrepResult:
    """Result from grep on a single directory."""
    directory: str
    pattern: str
    matches: List[str]
    match_count: int
    elapsed: float
    worker_id: int = -1
    error: Optional[str] = None

    @property
    def success(self) -> bool:
        return self.error is None

    def __str__(self) -> str:
        if self.error:
            return f"[ERROR] {self.directory}: {self.error}"
        return f"[W{self.worker_id}] [{self.match_count:4d} matches] {self.directory} ({self.elapsed:.3f}s)"


class GrepWorker(ProcessTask):
    """
    A worker that processes a batch of directories in a separate process.

    Encapsulates its own driver thread - caller just calls:
        worker.process_batch(directories, results_queue, **options)
    """

    def __init__(self, worker_id: int):
        super().__init__(f"Worker-{worker_id}")
        self.worker_id = worker_id
        self.jobs_completed = 0
        self._driver_thread: Optional[threading.Thread] = None

    def run(self):
        """Process loop - handles grep requests until shutdown."""
        while not self._stop_requested:
            self.select(timeout=0.5)

    @entry
    def grep_one(self, directory: str, pattern: str,
                 recursive: bool = True,
                 ignore_case: bool = False,
                 max_matches: Optional[int] = None,
                 file_pattern: Optional[str] = None) -> GrepResult:
        """Grep a single directory."""
        start_time = time.time()

        cmd = ["grep"]
        if recursive:
            cmd.append("-r")
        if ignore_case:
            cmd.append("-i")
        cmd.extend(["-n", "--color=never"])

        if max_matches:
            cmd.extend(["-m", str(max_matches)])
        if file_pattern:
            cmd.extend(["--include", file_pattern])

        cmd.extend([pattern, directory])

        try:
            result = subprocess.run(cmd, capture_output=True, text=True, timeout=60.0)
            elapsed = time.time() - start_time

            matches = []
            if result.stdout:
                matches = [line for line in result.stdout.strip().split('\n') if line]

            self.jobs_completed += 1

            return GrepResult(
                directory=directory,
                pattern=pattern,
                matches=matches,
                match_count=len(matches),
                elapsed=elapsed,
                worker_id=self.worker_id
            )

        except subprocess.TimeoutExpired:
            return GrepResult(
                directory=directory, pattern=pattern, matches=[], match_count=0,
                elapsed=time.time() - start_time, worker_id=self.worker_id,
                error="Timeout"
            )
        except Exception as e:
            return GrepResult(
                directory=directory, pattern=pattern, matches=[], match_count=0,
                elapsed=time.time() - start_time, worker_id=self.worker_id,
                error=str(e)
            )

    @entry
    def shutdown(self) -> int:
        """Shutdown and return jobs completed."""
        self.stop()
        return self.jobs_completed

    # --- High-level API: process a batch with internal driver thread ---

    def process_batch(self,
                      directories: List[str],
                      pattern: str,
                      results_queue: Queue,
                      **grep_options) -> None:
        """
        Process a batch of directories, putting results in the queue.

        This method spawns an internal driver thread that feeds work to
        the ProcessTask. Call this AFTER start().

        Args:
            directories: List of directories to grep
            pattern: Pattern to search for
            results_queue: Thread-safe queue to put results into
            **grep_options: Options passed to grep_one()
        """
        def driver():
            for directory in directories:
                try:
                    result = self.grep_one(directory, pattern, **grep_options)
                    results_queue.put(result)
                except Exception as e:
                    results_queue.put(GrepResult(
                        directory=directory, pattern=pattern, matches=[],
                        match_count=0, elapsed=0, worker_id=self.worker_id,
                        error=str(e)
                    ))

        self._driver_thread = threading.Thread(target=driver, name=f"{self.name}-driver")
        self._driver_thread.start()

    def wait_completion(self) -> int:
        """Wait for batch processing to complete and shutdown. Returns jobs completed."""
        if self._driver_thread:
            self._driver_thread.join()
        jobs = self.shutdown()
        self.join(timeout=5.0)
        return jobs


class JobWeight:
    """Estimated work per job - affects optimal worker count."""
    LIGHT = "light"
    MEDIUM = "medium"
    HEAVY = "heavy"


def optimal_worker_count(num_jobs: int, job_weight: str = JobWeight.MEDIUM) -> int:
    """Calculate optimal number of workers."""
    if num_jobs <= 0:
        return 1

    cpu_count = os.cpu_count() or 4

    if job_weight == JobWeight.LIGHT:
        max_workers = cpu_count
        min_jobs_per_worker = 30
    elif job_weight == JobWeight.HEAVY:
        max_workers = cpu_count * 4
        min_jobs_per_worker = 5
    else:
        max_workers = cpu_count * 2
        min_jobs_per_worker = 15

    max_by_work = max(1, num_jobs // min_jobs_per_worker)
    return max(1, min(max_workers, max_by_work))


def parallel_grep(directories: List[str],
                  pattern: str,
                  num_workers: Optional[int] = None,
                  job_weight: str = JobWeight.MEDIUM,
                  recursive: bool = True,
                  ignore_case: bool = False,
                  max_matches_per_dir: Optional[int] = None,
                  file_pattern: Optional[str] = None,
                  verbose: bool = True) -> List[GrepResult]:
    """
    Run grep on multiple directories in parallel.

    Args:
        directories: List of directories to search
        pattern: Pattern to search for
        num_workers: Number of workers (None = auto-detect)
        job_weight: LIGHT, MEDIUM, or HEAVY (for auto-detection)
        recursive: Search subdirectories
        ignore_case: Case insensitive search
        max_matches_per_dir: Limit matches per directory
        file_pattern: Only search files matching pattern
        verbose: Print progress

    Returns:
        List of GrepResult for each directory
    """
    if not directories:
        return []

    # Auto-detect worker count
    auto_detected = num_workers is None
    if auto_detected:
        num_workers = optimal_worker_count(len(directories), job_weight)

    if verbose:
        label = f" (auto, {job_weight})" if auto_detected else ""
        print(f"Parallel grep: {len(directories)} directories, {num_workers} workers{label}")

    start_time = time.time()
    results_queue = Queue()

    # Split work among workers
    chunks = [[] for _ in range(num_workers)]
    for i, d in enumerate(directories):
        chunks[i % num_workers].append(d)

    # Create workers, start them, and give them their chunks
    workers = []
    grep_options = {
        "recursive": recursive,
        "ignore_case": ignore_case,
        "max_matches": max_matches_per_dir,
        "file_pattern": file_pattern
    }

    for i, chunk in enumerate(chunks):
        if not chunk:  # Skip empty chunks
            continue
        worker = GrepWorker(i)
        worker.start()
        workers.append(worker)

    time.sleep(0.2)  # Let workers initialize

    # Start processing (each worker drives itself)
    for worker, chunk in zip(workers, chunks):
        worker.process_batch(chunk, pattern, results_queue, **grep_options)

    # Collect results
    results = []
    total = len(directories)
    while len(results) < total:
        result = results_queue.get(timeout=120)
        results.append(result)
        if verbose and len(results) % max(1, total // 5) == 0:
            print(f"  Progress: {len(results)}/{total}")

    # Shutdown workers
    worker_stats = []
    for worker in workers:
        jobs = worker.wait_completion()
        worker_stats.append(jobs)

    elapsed = time.time() - start_time

    if verbose:
        total_matches = sum(r.match_count for r in results)
        print(f"Completed: {len(results)} dirs in {elapsed:.2f}s, {total_matches} matches")

    return results


#---------------------------------------------------------------------------
# Demo
#---------------------------------------------------------------------------

def create_test_directories(base_path: str, num_dirs: int) -> List[str]:
    """Create test directories with sample files."""
    import shutil

    if os.path.exists(base_path):
        shutil.rmtree(base_path)
    os.makedirs(base_path)

    directories = []
    for i in range(num_dirs):
        dir_path = os.path.join(base_path, f"project_{i:03d}")
        os.makedirs(dir_path)

        for j in range(10):
            with open(os.path.join(dir_path, f"file_{j}.py"), 'w') as f:
                f.write(f"# Project {i}\ndef func_{j}(): pass\n")
                if i % 3 == 0:
                    f.write("# TODO: implement\n")
                if i % 5 == 0:
                    f.write("# FIXME: bug here\n")

        directories.append(dir_path)

    return directories


def demo_show_parallelism():
    """Visually demonstrate parallel execution."""
    print("\n" + "="*70)
    print("DEMO: Visualizing Parallel Execution")
    print("="*70)

    test_base = "/tmp/parallel_grep_test"
    directories = create_test_directories(test_base, 40)

    auto_workers = optimal_worker_count(len(directories), JobWeight.MEDIUM)
    print(f"\n40 directories → auto-detected {auto_workers} workers")
    print("Watch the worker IDs - results arrive interleaved from different workers")
    print("because they execute in PARALLEL:\n")

    results = parallel_grep(
        directories=directories,
        pattern="def",
        num_workers=None,
        verbose=False
    )

    # Show results in completion order
    print("Results in completion order (interleaved = parallel!):")
    print("-" * 60)
    for i, r in enumerate(results[:20]):  # Show first 20
        dir_name = os.path.basename(r.directory)
        print(f"  {i+1:2d}. Worker-{r.worker_id} completed {dir_name}: {r.match_count} matches ({r.elapsed:.3f}s)")
    if len(results) > 20:
        print(f"  ... and {len(results) - 20} more")

    # Group by worker to show distribution
    print("\nJobs per worker:")
    print("-" * 60)
    from collections import defaultdict
    by_worker = defaultdict(list)
    for r in results:
        by_worker[r.worker_id].append(r.directory)

    for wid in sorted(by_worker.keys()):
        dirs = by_worker[wid]
        print(f"  Worker-{wid}: {len(dirs)} jobs")

    import shutil
    shutil.rmtree(test_base)


def demo_scaling():
    """Demonstrate speedup with different worker counts."""
    print("\n" + "="*70)
    print("DEMO: Scaling with Worker Count")
    print("="*70)

    test_base = "/tmp/parallel_grep_test"
    num_dirs = 100

    print(f"\nCreating {num_dirs} test directories...")
    directories = create_test_directories(test_base, num_dirs)
    print(f"Created {len(directories)} directories with {num_dirs * 10} files total")

    # Show auto-detection with different job weights
    cpu_count = os.cpu_count() or 4
    print(f"\nAuto-detection based on job weight:")
    print(f"  CPU cores: {cpu_count}")
    for weight in [JobWeight.LIGHT, JobWeight.MEDIUM, JobWeight.HEAVY]:
        workers = optimal_worker_count(len(directories), weight)
        print(f"  {weight:6s} jobs → {workers:2d} workers")

    print("\n--- Comparing different worker counts ---\n")

    results_summary = []

    for num_workers in [1, 2, 4, 8, None]:  # None = auto
        label = f"{num_workers}" if num_workers else "auto"
        actual_workers = num_workers if num_workers else optimal_worker_count(len(directories))
        print(f">>> Testing with {label} worker(s) (actual: {actual_workers})...")

        start = time.time()
        results = parallel_grep(
            directories=directories,
            pattern="TODO",
            num_workers=num_workers,
            file_pattern="*.py",
            verbose=False
        )
        elapsed = time.time() - start

        total_matches = sum(r.match_count for r in results)
        results_summary.append((label, actual_workers, elapsed, total_matches))
        print(f"    Time: {elapsed:.2f}s, Matches: {total_matches}")

    # Show speedup table
    print("\n" + "="*60)
    print("SPEEDUP SUMMARY:")
    print("-"*60)
    print(f"{'Workers':>10} {'Actual':>8} {'Time (s)':>12} {'Speedup':>10}")
    print("-"*60)

    baseline = results_summary[0][2]  # 1 worker time
    for label, actual, elapsed, _ in results_summary:
        speedup = baseline / elapsed
        marker = " ← auto" if label == "auto" else ""
        print(f"{label:>10} {actual:>8} {elapsed:>12.2f} {speedup:>10.2f}x{marker}")

    import shutil
    shutil.rmtree(test_base)


def demo_api():
    """Demonstrate the clean API."""
    print("\n" + "="*70)
    print("DEMO: Clean Parallel Grep API")
    print("="*70)

    test_base = "/tmp/parallel_grep_test"
    directories = create_test_directories(test_base, 100)
    print(f"Created {len(directories)} test directories\n")

    # Simple usage - just call parallel_grep
    print("--- Basic usage (auto workers) ---")
    results = parallel_grep(directories, "TODO")

    print(f"\nTop 5 results:")
    for r in sorted(results, key=lambda x: x.match_count, reverse=True)[:5]:
        print(f"  {r}")

    # With explicit worker count
    print("\n--- With explicit worker count ---")
    results = parallel_grep(
        directories,
        "def",
        num_workers=4,
        file_pattern="*.py",
        verbose=True
    )

    # Cleanup
    import shutil
    shutil.rmtree(test_base)


if __name__ == "__main__":
    demo_show_parallelism()
    demo_scaling()
    demo_api()

    print("\n" + "="*70)
    print("All demos completed!")
    print("="*70)
