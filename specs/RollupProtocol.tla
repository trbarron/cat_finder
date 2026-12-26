--------------------------- MODULE RollupProtocol ---------------------------
EXTENDS Integers, FiniteSets

CONSTANTS
    OldRows,          \* Finite set of raw rows belonging to an old day D (e.g. {1, 2})
    LateRows,         \* Finite set of late-arriving rows for day D (e.g. {3})
    UseDedupFix       \* FALSE = current bug (double counts), TRUE = details skips summarized dates

VARIABLES
    committed,        \* Rows successfully written by the Pi for day D
    catData,          \* Rows currently in DynamoDB catData for day D
    s3Archive,        \* Rows archived in S3 for day D
    summaryWritten,   \* BOOLEAN: whether catDataRollup has a summary for day D
    summaryCount,     \* Integer count stored in catDataRollup for day D
    cleanupState,     \* "idle" | "archived" | "summarized" | "deleting"
    toDelete,         \* Subset of catData rows scheduled for deletion in current cleanup run
    cacheLoaded,      \* BOOLEAN: whether details Lambda warm cache holds rollup
    cachedSummary,    \* Cached summary count (0 if none)
    cachedHasSummary  \* Cached summaryWritten flag

vars == <<committed, catData, s3Archive, summaryWritten, summaryCount,
          cleanupState, toDelete, cacheLoaded, cachedSummary, cachedHasSummary>>

AllRows == OldRows \cup LateRows

TypeOK ==
    /\ committed \subseteq AllRows
    /\ catData \subseteq committed
    /\ s3Archive \subseteq committed
    /\ summaryWritten \in BOOLEAN
    /\ summaryCount \in 0..Cardinality(AllRows)
    /\ cleanupState \in {"idle", "archived", "summarized", "deleting"}
    /\ toDelete \subseteq catData
    /\ cacheLoaded \in BOOLEAN
    /\ cachedSummary \in 0..Cardinality(AllRows)
    /\ cachedHasSummary \in BOOLEAN

Init ==
    /\ committed = OldRows
    /\ catData = OldRows
    /\ s3Archive = {}
    /\ summaryWritten = FALSE
    /\ summaryCount = 0
    /\ cleanupState = "idle"
    /\ toDelete = {}
    /\ cacheLoaded = FALSE
    /\ cachedSummary = 0
    /\ cachedHasSummary = FALSE

\* A late row arrives from the Pi for day D (e.g. retried or clock skew).
PiWriteLateRow(r) ==
    /\ r \in LateRows \ committed
    /\ committed' = committed \cup {r}
    /\ catData' = catData \cup {r}
    /\ UNCHANGED <<s3Archive, summaryWritten, summaryCount, cleanupState, toDelete,
                   cacheLoaded, cachedSummary, cachedHasSummary>>

\* Step 1 of roll_up_day: scan day D rows from catData and merge into S3 archive.
CleanupArchive ==
    /\ cleanupState = "idle"
    /\ catData # {}
    /\ s3Archive' = s3Archive \cup catData
    /\ toDelete' = catData
    /\ cleanupState' = "archived"
    /\ UNCHANGED <<committed, catData, summaryWritten, summaryCount,
                   cacheLoaded, cachedSummary, cachedHasSummary>>

\* Step 2 of roll_up_day: rebuild summary from full S3 archive and write catDataRollup.
CleanupWriteSummary ==
    /\ cleanupState = "archived"
    /\ summaryWritten' = TRUE
    /\ summaryCount' = Cardinality(s3Archive)
    /\ cleanupState' = "summarized"
    /\ UNCHANGED <<committed, catData, s3Archive, toDelete,
                   cacheLoaded, cachedSummary, cachedHasSummary>>

\* Step 3 of roll_up_day: delete scanned rows one by one (modeling partial batch failure).
CleanupDeleteOne(r) ==
    /\ cleanupState \in {"summarized", "deleting"}
    /\ r \in toDelete
    /\ catData' = catData \ {r}
    /\ toDelete' = toDelete \ {r}
    /\ cleanupState' = IF toDelete \ {r} = {} THEN "idle" ELSE "deleting"
    /\ UNCHANGED <<committed, s3Archive, summaryWritten, summaryCount,
                   cacheLoaded, cachedSummary, cachedHasSummary>>

\* Lambda crash / timeout at any point mid-rollup.
CleanupCrash ==
    /\ cleanupState # "idle"
    /\ cleanupState' = "idle"
    /\ toDelete' = {}
    /\ UNCHANGED <<committed, catData, s3Archive, summaryWritten, summaryCount,
                   cacheLoaded, cachedSummary, cachedHasSummary>>

\* Warm details Lambda refreshes its 5-minute catDataRollup cache.
DetailsRefreshCache ==
    /\ cacheLoaded' = TRUE
    /\ cachedSummary' = summaryCount
    /\ cachedHasSummary' = summaryWritten
    /\ UNCHANGED <<committed, catData, s3Archive, summaryWritten, summaryCount,
                   cleanupState, toDelete>>

Next ==
    \/ \E r \in LateRows : PiWriteLateRow(r)
    \/ CleanupArchive
    \/ CleanupWriteSummary
    \/ \E r \in AllRows : CleanupDeleteOne(r)
    \/ CleanupCrash
    \/ DetailsRefreshCache

\* What checoRestEndpointDetails computes for day D on a fresh or cached read.
DetailsReadFresh ==
    IF UseDedupFix /\ summaryWritten
    THEN summaryCount
    ELSE summaryCount + Cardinality(catData)

DetailsReadCached ==
    IF ~cacheLoaded THEN DetailsReadFresh
    ELSE IF UseDedupFix /\ cachedHasSummary
         THEN cachedSummary
         ELSE cachedSummary + Cardinality(catData)

\* INVARIANT 1: No committed detection is ever permanently lost across any crash.
NoDataLoss ==
    committed \subseteq (catData \cup s3Archive)

\* INVARIANT 2: Details endpoint never over-counts (no double-counting).
NoDoubleCountOnFreshRead ==
    DetailsReadFresh <= Cardinality(committed)

NoDoubleCountOnCachedRead ==
    DetailsReadCached <= Cardinality(committed)

\* INVARIANT 3: Rollup summary never exceeds committed rows.
SummaryBounded ==
    summaryCount <= Cardinality(committed)

\* LIVENESS (under fairness of cleanup without perpetual crashes):
\* Eventually catData is drained and rollupSummary equals all committed rows.
Fairness ==
    /\ WF_vars(CleanupArchive)
    /\ WF_vars(CleanupWriteSummary)
    /\ \A r \in AllRows : WF_vars(CleanupDeleteOne(r))

Spec == Init /\ [][Next]_vars /\ Fairness

EventuallyConsistent ==
    <> (catData = {} /\ summaryWritten /\ summaryCount = Cardinality(committed))
=============================================================================
