# Candidate F fixed target-host commands

Host profile: `lair-lab`. Repo worktree: `/root/lair-measurements/qwen25-small-cpu/repo-q4k-residency-placement` at detached HEAD `b339706af1a1602f8b09669f34f87abd5ef1f26d`. Each command ran from the repo worktree under `timeout 2400`, with stdout/stderr redirected to `logs/<name>.log`.

```bash
cd /root/lair-measurements/qwen25-small-cpu/repo-q4k-residency-placement

taskset -c 0-15 /usr/local/dotnet/dotnet bench/Lair.Bench/bin/Release/net10.0/Lair.Bench.dll q4k-widebatch --threads 8 --reps 7 --shapes 11008x2048,2048x11008 --counts 32,64 --integer-dot --repacked-residency 8 --repacked-cap-mb auto --repacked-residency-node auto > logs/t8_phys.log 2>&1 # exit=0

taskset -c 0-15,32-47 /usr/local/dotnet/dotnet bench/Lair.Bench/bin/Release/net10.0/Lair.Bench.dll q4k-widebatch --threads 16 --reps 7 --shapes 11008x2048,2048x11008 --counts 32,64 --integer-dot --repacked-residency 8 --repacked-cap-mb auto --repacked-residency-node auto > logs/t16_ht.log 2>&1 # exit=0

/usr/local/dotnet/dotnet bench/Lair.Bench/bin/Release/net10.0/Lair.Bench.dll q4k-widebatch --threads 32 --reps 7 --shapes 11008x2048,2048x11008 --counts 32,64 --integer-dot --repacked-residency 8 --repacked-cap-mb auto --repacked-residency-node auto > logs/unpinned_t32.log 2>&1 # exit=0
```
