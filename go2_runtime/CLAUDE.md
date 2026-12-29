# go2_runtime

Our own lightweight program for running a Unitree Go2 EDU, replacing as much of
Unitree's onboard software as possible. An example of issues: the robot
sometimes starts its voice assistant while running our policies, and we do not
trust software we cannot see.

Read before changing anything:

- `README.md`: what exists, how to build and run it
- `docs/architecture.md`: what is implemented where and why, and what comes next
- `docs/go2.md`: how the robot works, what is confirmed and what is only reported
- `docs/policy.md`: the policy file that QGym exports
- `docs/development.md`: tests, simulator setup, sources

## Rules

- Keep this folder independent of the rest of QGym. The only link is the policy file
  that QGym exports.
- Never run `go2d` or `go2ctl` on a real robot interface without being asked. On
  this machine use `lo`. `go2ctl` always uses domain 0, which is the robot's.
- Keep it simple and lean. Prefer clear names and small functions over comments;
  comment only what the code cannot show.
- When something is proven better, make it the only way. Do not add an option.
- Say what was tested and where: unit test, fake robot, simulator or real robot.
  Update `docs/go2.md` when a "reported" fact is confirmed or disproved.
- Commit or push only when asked.

## Check a change

```bash
cmake -S . -B build && cmake --build build -j4
ctest --test-dir build --output-on-failure
```

Then run the simulator from `docs/development.md` if motor behaviour changed.
