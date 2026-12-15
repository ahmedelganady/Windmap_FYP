"""(a) List every variable the drone can log and check the presets against it.

    python scripts/01_list_log_vars.py                # everything, by group
    python scripts/01_list_log_vars.py --grep rpm     # names containing "rpm"
    python scripts/01_list_log_vars.py --params       # parameters as well
    python scripts/01_list_log_vars.py --dry-run      # simulated drone, no radio

The full list is also saved under data/drone_tables/ as a record.
"""
import argparse
import sys
import textwrap
from datetime import datetime

from windmap_hw import DroneError, cflog, config, connect, drone
from windmap_hw.fakes import reference_log_types


def print_grouped(types, needle):
    groups = {}
    for name, ctype in types.items():
        if needle and needle.lower() not in name.lower():
            continue
        group, member = name.split(".", 1)
        groups.setdefault(group, []).append(f"{member}:{ctype.replace('_t', '')}")
    for group in sorted(groups):
        body = ", ".join(groups[group])
        print(textwrap.fill(f"{group}  {body}", width=100, subsequent_indent="    "))
    return sum(len(members) for members in groups.values())


def compare_with_snapshot(types):
    snapshot = reference_log_types()
    added = sorted(set(types) - set(snapshot))
    removed = sorted(set(snapshot) - set(types))
    changed = sorted(n for n in set(types) & set(snapshot) if types[n] != snapshot[n])
    if not (added or removed or changed):
        print(f"Same {len(types)} variables as the snapshot of 2026-12-14 (firmware 2026.08).")
        return
    print("DIFFERENT from the snapshot of 2026-12-14 (firmware changed?):")
    for label, names in (("new", added), ("gone", removed), ("type changed", changed)):
        if names:
            print(textwrap.fill(f"  {label}: {', '.join(names)}", width=100,
                                subsequent_indent="      "))


def check_presets(types):
    all_ok = True
    for preset, names in config.PRESETS.items():
        missing = [n for n in names if n not in types]
        if missing:
            all_ok = False
            print(f"\nPreset '{preset}': MISSING on this drone:")
            try:
                cflog.check_names(names, types)
            except cflog.LogSetupError as e:
                print("\n".join(str(e).splitlines()[1:]))
            continue
        blocks = cflog.pack_blocks(names, types)
        total = sum(cflog.block_bytes(b, types) for b in blocks)
        print(f"\nPreset '{preset}': all {len(names)} names OK, {total} bytes, "
              f"{len(blocks)} blocks = {len(blocks) * config.LOG_RATE_HZ} packets/s "
              f"at {config.LOG_RATE_HZ} Hz")
        for i, block in enumerate(blocks):
            print(textwrap.fill(f"  block {i} ({cflog.block_bytes(block, types)} B): "
                                + " ".join(block), width=100, subsequent_indent="      "))
    return all_ok


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--grep", default="", help="only show names containing this text")
    parser.add_argument("--params", action="store_true", help="also list parameters")
    parser.add_argument("--dry-run", action="store_true", help="simulated drone, no radio")
    args = parser.parse_args()

    try:
        with connect(dry_run=args.dry_run) as cf:
            facts = drone.print_info(cf)
            types = cflog.toc_types(cf)
            params = {f"{g}.{n}": el.ctype for g, members in cf.param.toc.toc.items()
                      for n, el in members.items()}
            values = {f"{g}.{n}": v for g, members in cf.param.values.items()
                      for n, v in members.items()}
    except DroneError as e:
        print(f"ERROR: {e}")
        return 1

    print(f"\n=== Loggable variables ({len(types)}) ===")
    shown = print_grouped(types, args.grep)
    if args.grep:
        print(f"({shown} names contain '{args.grep}')")
    if args.params:
        print(f"\n=== Parameters ({len(params)}), name:type = value ===")
        for name in sorted(params):
            if not args.grep or args.grep.lower() in name.lower():
                print(f"  {name}:{params[name].replace('_t', '')} = {values.get(name, '?')}")

    print()
    compare_with_snapshot(types)
    all_ok = check_presets(types)

    if not args.dry_run:
        folder = config.DATA_DIR / "drone_tables"
        folder.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now().strftime("%Y-%m-%d_%H%M%S")
        path = folder / f"log_variables_{facts['firmware'].split()[0]}_{stamp}.txt"
        path.write_text("".join(f"{name} {ctype}\n" for name, ctype in types.items()))
        print(f"\nSaved the full list to {path}")
    return 0 if all_ok else 2


if __name__ == "__main__":
    sys.exit(main())
