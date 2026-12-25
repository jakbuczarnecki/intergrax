# Confirmation of the second repair set at the candidate head (not a verdict)

Item AFS-W7-05-P181, work package WP-G (FRZ-SEC 01..10, FRZ-TEN 01..12).

- Candidate head read: `14db7353cbb8aa74cf25cd76210d3f368e660809` (`afs-final-repair-package-2`, not merged, not pinned). It holds the second and third repair sets.
- Compared with my previous read at `S = f8aae0177bdcdbaa61a29ed19fac6b20faf94548`.
- This read counts for nothing until a verdict is stated at a pinned M3. It changes no row status.

## 1. Facts named at S as failing a row

| Row | Fact label | Still true | File and line |
|---|---|---|---|
| none | no fact of this package failed a row at S | - | - |

No fact that by itself fails a row of this package was found at the candidate either (limits in section 3).

## 2. Every row

| Row | Result at S | Result at 14db7353 | Places read / reason | To confirm at M3 |
|---|---|---|---|---|
| SEC-01 | WOULD PASS | untouched by S..14db7353: result at S stands | | as before |
| SEC-02 | WOULD PASS | untouched by S..14db7353: result at S stands | | as before |
| SEC-03 | WOULD PASS | WOULD PASS | A provider error now propagates out of `websearch/pipeline/search_and_read.py`. The four shipped `WebSearchProvider` clients handle their own search request errors (they return an empty list), so a request URL carrying a key does not travel that way. Reddit token errors carry no secret in the URL (basic auth). Log search adds no secret handling. | secret boundary gate |
| SEC-04 | WOULD PASS | untouched by S..14db7353: result at S stands | | as before |
| SEC-05 | NOT DETERMINABLE (untouched at S) | untouched by S..14db7353: result at S stands | | class E: Linux substrate replay |
| SEC-06 | WOULD PASS | WOULD PASS | `registry/web_search_resolution.py`: explicit ordered selection resolved through the same catalog, type check kept, no silent skip. No plugin discovery, provenance or registry factory path changed. | SEC-06 tests (`unit` only) by name |
| SEC-07 | untouched | untouched by S..14db7353: result at S stands | | none |
| SEC-08 | WOULD PASS | WOULD PASS | Web search now needs an explicit provider selection; the two hard-coded default providers and the default LangGraph node are gone. Log search goes through the typed `LogSearchBackend` capability (Elasticsearch, OpenSearch) and no longer through a private client attribute; the query still goes to the backend bound for role `logs`. OpenSearch log content can now reach the tool output through that same explicit binding. | boundary and injection tests |
| SEC-09 | WOULD PASS | untouched by S..14db7353: result at S stands | | retention tests |
| SEC-10 | untouched | untouched by S..14db7353: result at S stands | | none |
| TEN-01 | untouched | untouched by S..14db7353: result at S stands | | as before |
| TEN-02 | WOULD PASS | untouched by S..14db7353: result at S stands | | as before |
| TEN-03 | untouched | untouched by S..14db7353: result at S stands | | as before |
| TEN-04 | WOULD PASS | WOULD PASS | `websearch_executor.py` changes construction only. Its optional query cache key holds no tenant; this predates the delta, the cache is off by default and no shipped code constructs it. | tenant suites |
| TEN-05 | WOULD PASS | WOULD PASS | Provider selection is explicit and ordered; a selected provider that cannot be built raises. No tenant is taken or dropped. | tenant provider binding tests |
| TEN-06 | untouched | untouched by S..14db7353: result at S stands | | as before |
| TEN-07 | untouched | untouched by S..14db7353: result at S stands | The log search tool reads an external log backend; it carried no tenant filter before and carries none now; it writes no evidence or trace. | as before |
| TEN-08 | WOULD PASS | untouched by S..14db7353: result at S stands | | as before |
| TEN-09 | WOULD PASS | untouched by S..14db7353: result at S stands | | as before |
| TEN-10 | WOULD PASS | untouched by S..14db7353: result at S stands | | as before |
| TEN-11 | untouched | untouched by S..14db7353: result at S stands | | as before |
| TEN-12 | WOULD PASS | WOULD PASS | `tests/qualification/tenant_x` and `tests/unit/runtime/security` unchanged. Static TENANT-X classification (not a test run), accepted evidence SHA to the candidate: 1962 changed production paths, 920 with tenant text; 577 inventoried, 208 non-serving, 132 without a tenant surface, 3 removed; violations none; exit 0. | tenant suites and delta gate at the new pin |

The fingerprint pin named before is unchanged: `TENANT_X_DELTA_PIN_SHA` has to move with the new pin.

## 3. Limits

- No test was run; green results at the candidate are not claimed. The only execution was the static classification above.
- The third set (manifest drift script and its test) and the boundary gate test edit bear on no row of this package and were judged by path only, as were the documentation edits (no document cited by this package is among them).
- The shipped search provider clients were read at their request and error handling lines, not in full.
