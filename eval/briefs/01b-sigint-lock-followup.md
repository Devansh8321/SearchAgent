For a Python bounded-concurrency job supervisor that must survive Ctrl+C /
SIGINT during shutdown, identify a concrete lock or waiter-queue failure mode
where an interrupted acquire leaves the concurrency primitive permanently
unusable. Prefer a reported bug with clear post-interrupt symptoms and a
root-cause explanation over general cancellation tutorials.
