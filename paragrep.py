#!/usr/bin/env python3
"""
paragrep - Parallel grep with grep-compatible command-line interface.

Usage:
    paragrep [OPTIONS] PATTERN [DIR1 DIR2 DIR3 ...]
    paragrep -r -i "TODO" /path/to/project1 /path/to/project2
    paragrep -rn --include="*.py" "def " ~/code/*
    paragrep [OPTIONS] PATTERN --dirs DIR1 DIR2 DIR3 ...

All standard grep options are supported, plus:
    --dirs DIR [DIR ...]    Directories to search in parallel
    -j, --workers N         Number of parallel workers (default: auto)
    --job-weight WEIGHT     light, medium, or heavy (for auto worker count)
    --path-pattern REGEX    Filter results by path pattern (regex)
    --color                 Force colored output
    --sort                  Sort output results
    --rg, --ripgrep         Use ripgrep instead of grep (faster)
    --no-rg                 Force grep even if ripgrep is available

Author: Hassan El Karouni
"""

import os
import sys
import re
import time
import argparse
import subprocess
import shutil
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass, field
from typing import List, Optional, Tuple


def has_ripgrep() -> bool:
    """Check if ripgrep (rg) is available."""
    print("RIPGREP IS AVAILABLE")
    return shutil.which("rg") is not None


@dataclass
class GrepResult:
    """Result from grep/ripgrep on a single directory."""
    directory: str
    matches: List[str] = field(default_factory=list)
    match_count: int = 0
    elapsed: float = 0.0
    returncode: int = 0
    error: Optional[str] = None
    tool: str = "grep"  # "grep" or "rg"

    @property
    def success(self) -> bool:
        return self.error is None and self.returncode in (0, 1)  # 1 = no match


def grep_one(args: Tuple[str, List[str], str]) -> GrepResult:
    """Run grep or ripgrep on a single directory with given arguments.

    This function runs in a worker process.

    Args:
        args: Tuple of (directory, grep_args, tool) where tool is "grep" or "rg"
    """
    directory, grep_args, tool = args
    start_time = time.time()

    # Build command: tool [args...] directory
    cmd = [tool] + grep_args + [directory]

    try:
        result = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=300.0
        )
        elapsed = time.time() - start_time

        matches = []
        if result.stdout:
            matches = [line for line in result.stdout.rstrip('\n').split('\n') if line]

        return GrepResult(
            directory=directory,
            matches=matches,
            match_count=len(matches),
            elapsed=elapsed,
            returncode=result.returncode,
            tool=tool
        )

    except subprocess.TimeoutExpired:
        return GrepResult(
            directory=directory, elapsed=time.time() - start_time,
            error="Timeout", tool=tool
        )
    except Exception as e:
        return GrepResult(
            directory=directory, elapsed=time.time() - start_time,
            error=str(e), tool=tool
        )


def optimal_worker_count(num_jobs: int, job_weight: str = "medium") -> int:
    """Calculate optimal worker count.

    Simple rule: use min(cpu_count, num_jobs) workers, capped at a reasonable max.
    """
    if num_jobs <= 0:
        return 1

    cpu_count = os.cpu_count() or 4

    # Cap workers at cpu_count (no point having more workers than cores)
    # Also cap at num_jobs (no point having more workers than jobs)
    # For IO-bound grep, we can use all cores
    max_workers = min(cpu_count, num_jobs, 32)  # Cap at 32 to avoid too many processes

    return max(1, max_workers)


def parallel_grep(directories: List[str],
                  grep_args: List[str],
                  num_workers: Optional[int] = None,
                  job_weight: str = "medium",
                  quiet: bool = False,
                  tool: str = "grep") -> List[GrepResult]:
    """
    Run grep/ripgrep in parallel across directories using ProcessPoolExecutor.

    Args:
        directories: List of directories to search
        grep_args: Arguments to pass to grep/rg (pattern, options, etc.)
        num_workers: Number of workers (None = auto)
        job_weight: light, medium, heavy
        quiet: Suppress progress output
        tool: "grep" or "rg" (ripgrep)
    """
    if not directories:
        return []

    if num_workers is None:
        num_workers = optimal_worker_count(len(directories), job_weight)

    if not quiet:
        tool_name = "ripgrep" if tool == "rg" else "grep"
        print(f"paragrep: searching {len(directories)} directories with {num_workers} workers using {tool_name}",
              file=sys.stderr)

    # Create work items: (directory, grep_args, tool) tuples
    work_items = [(d, grep_args, tool) for d in directories]

    results = []
    with ProcessPoolExecutor(max_workers=num_workers) as executor:
        # Submit all work
        futures = {executor.submit(grep_one, item): item[0] for item in work_items}

        # Collect results as they complete
        for future in as_completed(futures):
            try:
                result = future.result()
                results.append(result)
            except Exception as e:
                directory = futures[future]
                results.append(GrepResult(directory=directory, error=str(e), tool=tool))

    return results


def build_grep_args(args) -> List[str]:
    """Build grep arguments from parsed args."""
    grep_args = []

    # Boolean flags
    if args.extended_regexp:
        grep_args.append("-E")
    if args.fixed_strings:
        grep_args.append("-F")
    if args.basic_regexp:
        grep_args.append("-G")
    if args.perl_regexp:
        grep_args.append("-P")
    if args.ignore_case:
        grep_args.append("-i")
    if args.invert_match:
        grep_args.append("-v")
    if args.word_regexp:
        grep_args.append("-w")
    if args.line_regexp:
        grep_args.append("-x")
    if args.line_number:
        grep_args.append("-n")
    if args.with_filename:
        grep_args.append("-H")
    if args.no_filename:
        grep_args.append("-h")
    if args.count:
        grep_args.append("-c")
    if args.files_with_matches:
        grep_args.append("-l")
    if args.files_without_match:
        grep_args.append("-L")
    if args.only_matching:
        grep_args.append("-o")
    if args.recursive:
        grep_args.append("-r")
    if args.no_messages:
        grep_args.append("-s")
    if args.binary_files:
        grep_args.extend(["--binary-files", args.binary_files])
    if args.color:
        grep_args.append("--color=always")

    # Include/exclude patterns
    if args.include:
        for pattern in args.include:
            grep_args.extend(["--include", pattern])
    if args.exclude:
        for pattern in args.exclude:
            grep_args.extend(["--exclude", pattern])
    if args.exclude_dir:
        for pattern in args.exclude_dir:
            grep_args.extend(["--exclude-dir", pattern])

    # Context
    if args.after_context:
        grep_args.extend(["-A", str(args.after_context)])
    if args.before_context:
        grep_args.extend(["-B", str(args.before_context)])
    if args.context:
        grep_args.extend(["-C", str(args.context)])

    # Add pattern
    if args.regexp:
        for pattern in args.regexp:
            grep_args.extend(["-e", pattern])
    elif args.file:
        grep_args.extend(["-f", args.file])
    else:
        grep_args.append(args.pattern)

    return grep_args


def build_rg_args(args) -> List[str]:
    """Build ripgrep arguments from parsed args.

    Translates grep-style options to ripgrep equivalents.
    """
    rg_args = []

    # Ripgrep-specific: don't respect .gitignore by default (match grep behavior)
    rg_args.append("--no-ignore")

    # Ripgrep-specific: search hidden files (match grep behavior)
    rg_args.append("--hidden")

    # Pattern type flags
    if args.extended_regexp:
        pass  # rg uses Rust regex by default (similar to -E)
    if args.fixed_strings:
        rg_args.append("-F")
    if args.basic_regexp:
        pass  # Not directly supported, but most patterns work
    if args.perl_regexp:
        rg_args.append("-P")  # PCRE2 mode

    # Match modifiers
    if args.ignore_case:
        rg_args.append("-i")
    if args.invert_match:
        rg_args.append("-v")
    if args.word_regexp:
        rg_args.append("-w")
    if args.line_regexp:
        rg_args.append("-x")

    # Output control
    if args.line_number:
        rg_args.append("-n")
    if args.with_filename:
        rg_args.append("-H")
    if args.no_filename:
        rg_args.append("--no-filename")
    if args.count:
        rg_args.append("-c")
    if args.files_with_matches:
        rg_args.append("-l")
    if args.files_without_match:
        rg_args.append("--files-without-match")
    if args.only_matching:
        rg_args.append("-o")

    # Recursive is default for rg, but we still accept the flag
    # No need to add anything

    if args.no_messages:
        rg_args.append("--no-messages")

    if args.binary_files:
        if args.binary_files == "without-match":
            rg_args.append("--binary")  # Skip binary files
        elif args.binary_files == "text":
            rg_args.append("-a")  # Treat as text
        # "binary" is default

    if args.color:
        rg_args.append("--color=always")

    # Include/exclude patterns - rg uses glob patterns
    if args.include:
        for pattern in args.include:
            rg_args.extend(["-g", pattern])
    if args.exclude:
        for pattern in args.exclude:
            rg_args.extend(["-g", f"!{pattern}"])
    if args.exclude_dir:
        for pattern in args.exclude_dir:
            rg_args.extend(["-g", f"!{pattern}/"])

    # Context
    if args.after_context:
        rg_args.extend(["-A", str(args.after_context)])
    if args.before_context:
        rg_args.extend(["-B", str(args.before_context)])
    if args.context:
        rg_args.extend(["-C", str(args.context)])

    # Add pattern
    if args.regexp:
        for pattern in args.regexp:
            rg_args.extend(["-e", pattern])
    elif args.file:
        rg_args.extend(["-f", args.file])
    else:
        rg_args.append(args.pattern)

    return rg_args


def main():
    parser = argparse.ArgumentParser(
        description="Parallel grep - search directories in parallel",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__
    )

    # Pattern and directories
    parser.add_argument("pattern", nargs="?", help="Search pattern")
    parser.add_argument("directories", nargs="*", help="Directories to search")
    parser.add_argument("--dirs", nargs="+", dest="extra_dirs",
                        help="Additional directories (after --)")

    # Grep-compatible options
    parser.add_argument("-E", "--extended-regexp", action="store_true")
    parser.add_argument("-F", "--fixed-strings", action="store_true")
    parser.add_argument("-G", "--basic-regexp", action="store_true")
    parser.add_argument("-P", "--perl-regexp", action="store_true")
    parser.add_argument("-i", "--ignore-case", action="store_true")
    parser.add_argument("-v", "--invert-match", action="store_true")
    parser.add_argument("-w", "--word-regexp", action="store_true")
    parser.add_argument("-x", "--line-regexp", action="store_true")
    parser.add_argument("-n", "--line-number", action="store_true")
    parser.add_argument("-H", "--with-filename", action="store_true")
    parser.add_argument("--no-filename", action="store_true")
    parser.add_argument("-c", "--count", action="store_true")
    parser.add_argument("-l", "--files-with-matches", action="store_true")
    parser.add_argument("-L", "--files-without-match", action="store_true")
    parser.add_argument("-o", "--only-matching", action="store_true")
    parser.add_argument("-r", "-R", "--recursive", action="store_true")
    parser.add_argument("-s", "--no-messages", action="store_true")
    parser.add_argument("-q", "--quiet", "--silent", action="store_true")
    parser.add_argument("--binary-files", choices=["binary", "text", "without-match"])
    parser.add_argument("--color", action="store_true", help="Force colored output")

    # Include/exclude
    parser.add_argument("--include", action="append", default=[])
    parser.add_argument("--exclude", action="append", default=[])
    parser.add_argument("--exclude-dir", action="append", default=[])

    # Context
    parser.add_argument("-A", "--after-context", type=int)
    parser.add_argument("-B", "--before-context", type=int)
    parser.add_argument("-C", "--context", type=int)

    # Pattern specification
    parser.add_argument("-e", "--regexp", action="append")
    parser.add_argument("-f", "--file")

    # Paragrep-specific options
    parser.add_argument("-j", "--workers", type=int, help="Number of parallel workers")
    parser.add_argument("--job-weight", choices=["light", "medium", "heavy"],
                        default="medium", help="Job weight for auto worker count")
    parser.add_argument("--path-pattern", help="Filter results by path pattern (regex)")
    parser.add_argument("--sort", action="store_true", help="Sort output results")
    parser.add_argument("--stats", action="store_true", help="Show statistics")

    # Ripgrep options
    rg_group = parser.add_mutually_exclusive_group()
    rg_group.add_argument("--rg", "--ripgrep", action="store_true", dest="use_rg",
                          help="Use ripgrep instead of grep (faster)")
    rg_group.add_argument("--no-rg", action="store_true", dest="no_rg",
                          help="Force grep even if ripgrep is available")

    args = parser.parse_args()

    # Collect directories
    directories = args.directories or []
    if args.extra_dirs:
        directories.extend(args.extra_dirs)

    # Validate we have pattern and directories
    if not args.pattern and not args.regexp and not args.file:
        parser.error("No pattern specified")

    if not directories:
        parser.error("No directories specified")

    # Filter to valid directories
    valid_dirs = [d for d in directories if os.path.isdir(d)]
    if not valid_dirs:
        print("paragrep: no valid directories specified", file=sys.stderr)
        sys.exit(2)

    # Compile path pattern if specified
    path_regex = None
    if args.path_pattern:
        try:
            path_regex = re.compile(args.path_pattern)
        except re.error as e:
            print(f"paragrep: invalid path pattern: {e}", file=sys.stderr)
            sys.exit(2)

    # Select tool: ripgrep or grep
    if args.use_rg:
        if has_ripgrep():
            tool = "rg"
        else:
            print("paragrep: ripgrep (rg) not found, falling back to grep", file=sys.stderr)
            tool = "grep"
    elif args.no_rg:
        tool = "grep"
    else:
        # Auto-detect: prefer ripgrep if available
        tool = "rg" if has_ripgrep() else "grep"

    # Build args for the selected tool
    if tool == "rg":
        search_args = build_rg_args(args)
    else:
        search_args = build_grep_args(args)

    # Run parallel grep/ripgrep
    start_time = time.time()
    results = parallel_grep(
        valid_dirs,
        search_args,
        num_workers=args.workers,
        job_weight=args.job_weight,
        quiet=args.quiet and not args.stats,
        tool=tool
    )
    elapsed = time.time() - start_time

    # Collect all matches
    all_matches = []
    for r in results:
        if r.error:
            if not args.no_messages:
                print(f"paragrep: {r.directory}: {r.error}", file=sys.stderr)
        elif r.matches:
            all_matches.extend(r.matches)

    # Filter by path pattern if specified
    if path_regex:
        all_matches = [m for m in all_matches if path_regex.search(m)]

    # Sort if requested
    if args.sort:
        all_matches.sort()

    # Output results - use write() with explicit flushing to avoid buffer issues
    found_match = bool(all_matches)
    if not args.quiet:
        for line in all_matches:
            sys.stdout.write(line + '\n')
        sys.stdout.flush()

    # Stats
    if args.stats:
        total_matches = len(all_matches)
        errors = sum(1 for r in results if r.error)
        tool_name = "ripgrep" if tool == "rg" else "grep"
        print(f"\nparagrep: {len(valid_dirs)} directories, {total_matches} matches, "
              f"{errors} errors, {elapsed:.2f}s (using {tool_name})", file=sys.stderr)

    # Exit code (grep compatible)
    if any(r.error for r in results):
        sys.exit(2)
    elif found_match:
        sys.exit(0)
    else:
        sys.exit(1)


if __name__ == "__main__":
    main()
