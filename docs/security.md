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

The default process worker redirects output and scratch paths to a temporary directory.
Python audit hooks restrict ordinary file mutations and network connections. Native code
and child processes can bypass these hooks. For OS-level isolation, set
`MODEL_PREFLIGHT_ISOLATION=bubblewrap` on Linux with working user namespaces. This mode
mounts inputs read-only, isolates devices, network and PIDs, and blocks startup if isolation
fails. The included CPU image runs as non-root. Enforce the deployment controls above and
keep host GPU devices out of the CPU checker.

