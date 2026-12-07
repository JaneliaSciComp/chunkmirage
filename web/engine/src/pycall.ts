// How a Pyodide worker calls its Python. A worker runs one Python call at a time (Turns), so
// a call that waits does not let the next message's Python run in the middle of it.

/** One job at a time: each runs after every job started before it has settled. */
export class Turns {
  private last: Promise<unknown> = Promise.resolve();
  run<T>(job: () => T | Promise<T>): Promise<T> {
    const next = this.last.then(job);
    this.last = next.catch(() => undefined);
    return next;
  }
}
