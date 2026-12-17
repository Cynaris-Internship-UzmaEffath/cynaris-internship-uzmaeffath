# W10D2 - Self Review

## Implementation Checklist

- [x] Created LangGraph state machine.
- [x] Implemented classify, route and respond nodes.
- [x] Implemented conditional edges.
- [x] Verified technical request routing.
- [x] Verified general request routing.
- [x] Verified human-review routing.
- [x] Implemented interrupt() for human approval.
- [x] Implemented Command(resume=...) for resumption.
- [x] Tested five inputs successfully.
- [x] Avoided external LLM dependencies.

## Key Learning

Learned how LangGraph manages state transitions, conditional edges, checkpointing and human-in-the-loop workflows.

## Hardest Part

Implementing the interruption and resumption workflow while preserving graph state.

## Solution

Used MemorySaver for checkpointing and the same thread ID when resuming execution.

## Future Improvements

- Add more sophisticated classification.
- Introduce separate specialized response handlers.
- Add persistent checkpoint storage.
- Expand automated test coverage.

## Final Status

Implementation and five test cases completed successfully.
