# Security model

Candidate Python is untrusted. The controller does not import it. Local workers provide
process-level containment and cleanup, but a subprocess is not a security boundary against
hostile native code.

Production execution must use an external sandbox/container runtime with:

- a non-root user;
- no GPU devices;
- no network;
- a read-only root filesystem and candidate mount;
- a dedicated bounded writable temporary filesystem;
- dropped Linux capabilities and no-new-privileges;
- memory, CPU, PID, wall-time, and log-size enforcement.

Bounded startup requires Linux bubblewrap and working user namespaces. It isolates devices,
network and PIDs, mounts declared inputs read-only and permits writes only in private paths.
Missing isolation support blocks the check. This local containment does not replace deployment
controls against hostile native code. The included CPU image runs as non-root; the container
runtime must also enforce the controls above. Never expose host GPU devices to the CPU checker.

