In light of earlier revelations about Python cancellation and SIGINT teardown
pitfalls in bounded-concurrency supervisors, identify a concrete lock or
waiter-queue failure mode where an interrupted acquire leaves the concurrency
primitive permanently unusable. Prefer a reported bug with clear post-interrupt
symptoms and a root-cause explanation over general tutorials.
