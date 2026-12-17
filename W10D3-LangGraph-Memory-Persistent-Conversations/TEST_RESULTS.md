# W10D3 Test Results
## LangGraph + Memory — Persistent Conversations

**Project:** Cynaris Internship  
**Week:** 10  
**Day:** 3  
**Python:** 3.11.9  
**LangGraph:** 1.2.19  
**SQLite Checkpoint:** 3.1.3  
**Status:** PASSED

---

## 1. Functional Test Cases

| Test | Input | Expected Result | Actual Result | Status |
|---|---|---|---|---|
| 1 | Hello! | General classification | General classification | PASS |
| 2 | Explain LangGraph | Technical classification | Technical classification | PASS |
| 3 | What is SQLite checkpointing? | Technical classification | Technical classification | PASS |
| 4 | Reset my account password | Account classification | Account classification | PASS |
| 5 | Delete all customer records | Human approval interrupt | Paused and resumed after approval | PASS |

## 2. Conditional Routing

Verified routing from the classification node to the route node.

- General messages: approved route.
- Technical messages: approved route.
- Account messages: approved route.
- Sensitive messages: human approval required.

Sensitive operations are stopped when human approval is rejected.

## 3. Human-in-the-Loop Verification

Test input: Delete all customer records.

Observed execution:

1. Graph classified the request as sensitive.
2. Workflow paused using LangGraph interrupt.
3. Human approval was supplied.
4. Workflow resumed using Command(resume=...).
5. Response node executed successfully.

Result: PASS

Note: Approval was simulated through programmatic human input for this demonstration. No actual customer records were deleted.

## 4. Persistent Memory Verification

Database: data/conversation_memory.db

Conversation thread: cynaris-conversation-001

Verification performed in a separate Python process.

Observed output:

PERSISTENCE TEST: PASSED
RECOVERED HISTORY ENTRIES: 8

Recovered final history entry:

Assistant: This is an account-related query.
Please follow the verified account recovery procedure.

Result: PASS

This confirms that SQLite checkpointing preserves conversation state across application process restarts.

## 5. Final Test Summary

| Feature | Status |
|---|---|
| Three-node LangGraph | PASS |
| Classification | PASS |
| Conditional routing | PASS |
| Five test inputs | PASS |
| Human interruption | PASS |
| Human approval and resume | PASS |
| SQLite checkpointing | PASS |
| Persistent conversation recovery | PASS |

**Overall Result: 5/5 functional test inputs passed.**

## 6. Evidence

The PowerShell execution output and persistence verification output were observed during local testing.

Database artifact: data/conversation_memory.db
