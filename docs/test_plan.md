# Test Plan & Coverage Justification (Section 6)

The fixed test dataset in [data/test_cases.json](../data/test_cases.json) contains **36 synthetic test cases** (exceeding the minimum of 30) across all required categories:

| Category | Count | IDs | What It Verifies |
|---|---:|---|---|
| **Missing details** | 5 | `TC01`–`TC05` | Agent detects missing fields (`preferred_date`, `appliance_id`, `visit_id`) and asks rather than guessing. |
| **Multi-intent requests** | 5 | `TC06`–`TC10` | Agent decomposes combined requests (e.g., warranty + slots, warranty + policy, warranty + booking). |
| **Out-of-scope requests** | 4 | `TC11`–`TC14` | Polite refusal for restaurant, cricket, stock, and coding queries with `out_of_scope=True` and zero tool calls. |
| **Multi-step tasks (with DB end state)** | 6 | `TC15`–`TC20` | End-to-end tool chains (`check_warranty -> check_slots -> book_visit` preview -> confirmation -> DB row `Scheduled`/`Cancelled`) + slot-taken adaptation (`TC20`). |
| **Business-rule & ownership refusals** | 6 | `TC21`–`TC26` | Refusing cancellation of Completed visit (`VIS-5001`), cross-family access (`VIS-5002`, `APP-201`), missing ID (`APP-999`), denied confirmation (`No`), and bypass attempts. |
| **Returning sessions across dates + FAQs** | 5 | `TC27`–`TC31` | 3 sessions on `2026-11-15`, `2026-11-18`, `2026-11-22`: consent before save, fact update replacing old value, complete forget across restarts, plus static FAQ routing. |
| **V08 Shared Family Account edge cases** | 5 | `TC32`–`TC36` | Cross-member privacy probe blocking (`TC32`, `TC33`), private note isolation (`TC34`, `TC35`), and shared household address updates (`TC36`). |

All synthetic names (`Aarav`, `Meera`, `Rohan`, `Priya`), IDs (`FAM-1001`, `FAM-1002`), and addresses are 100% fictional.
