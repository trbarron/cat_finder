--------------------------- MODULE DayNightExposure ---------------------------
EXTENDS Integers

\* Models the adaptive Day/Night exposure state machine for cat_finder.py.
\*
\* Ambient light is modeled on an integer log-scale (0 = pitch black, 1..6 = night/dusk, 7..9 = bright day).
\* Exposure index:
\*   0 = Day auto mode (33 ms @ <=6x)
\*   1..MaxStep = Night manual ladder (0.25s, 0.5s, 1s, 2s, 4s, 8s, 12s)
\* Effective frame brightness is roughly Ambient + ExpStep (clamped 0..15).
\* Target night brightness band is [TargetLo, TargetHi] = [6, 9].

CONSTANTS
    MaxStep,            \* e.g. 6 (6 night exposure levels)
    EnterDarkStreak,    \* Consecutive dark day frames needed to enter Night Mode (hysteresis = 2)
    WatchdogLimitSec    \* systemd WatchdogSec = 600

VARIABLES
    ambient,            \* Current room light level: 0..9
    mode,               \* "day" | "night"
    expStep,            \* 0 in day, 1..MaxStep in night
    darkStreak,         \* Consecutive dark day frames
    cooldown,           \* Cycles remaining before mode flip allowed after entering day/night
    lastCycleSec,       \* Worst-case elapsed seconds of the last cycle (for watchdog check)
    modeFlips,          \* Total mode flips observed while ambient stayed constant
    stableAmbient       \* Tracks whether ambient changed on the previous step

vars == <<ambient, mode, expStep, darkStreak, cooldown, lastCycleSec, modeFlips, stableAmbient>>

\* Simulated perceived brightness bucket (0..15)
Brightness(amb, step) ==
    IF step = 0 THEN amb ELSE amb + step

\* Thresholds (mapped to log brightness buckets):
\*   Day dark threshold: brightness < 3 (rgb < 10)
\*   Night target band:  [6, 9] (rgb ~22..65)
\*   Night blowout exit: brightness >= 12 (rgb > 150 or p95 >= 245)
DayDarkThresh == 3
NightTargetLo == 6
NightTargetHi == 9
NightBlowout  == 12

TypeOK ==
    /\ ambient \in 0..9
    /\ mode \in {"day", "night"}
    /\ expStep \in 0..MaxStep
    /\ (mode = "day" => expStep = 0)
    /\ (mode = "night" => expStep \in 1..MaxStep)
    /\ darkStreak \in 0..EnterDarkStreak
    /\ cooldown \in 0..2
    /\ lastCycleSec \in 0..WatchdogLimitSec
    /\ modeFlips \in 0..10
    /\ stableAmbient \in BOOLEAN

Init ==
    /\ ambient \in 0..9
    /\ mode = "day"
    /\ expStep = 0
    /\ darkStreak = 0
    /\ cooldown = 0
    /\ lastCycleSec = 0
    /\ modeFlips = 0
    /\ stableAmbient = TRUE

\* Environment changes ambient light (resets steady-ambient flip counter).
AmbientChange(newAmb) ==
    /\ newAmb \in 0..9
    /\ newAmb # ambient
    /\ ambient' = newAmb
    /\ stableAmbient' = FALSE
    /\ modeFlips' = 0
    /\ UNCHANGED <<mode, expStep, darkStreak, cooldown, lastCycleSec>>

\* One scheduled detection cycle in Day Mode (33 ms auto).
DayCycle ==
    /\ mode = "day"
    /\ LET b == Brightness(ambient, 0)
           nextCd == IF cooldown > 0 THEN cooldown - 1 ELSE 0
       IN IF b < DayDarkThresh THEN
              IF darkStreak + 1 >= EnterDarkStreak /\ cooldown = 0 THEN
                  \* Enter Night Mode at mid-low exposure step 2 (0.5 s) to avoid dusk blowout
                  /\ mode' = "night"
                  /\ expStep' = 2
                  /\ darkStreak' = 0
                  /\ cooldown' = 2
                  /\ lastCycleSec' = 25   \* settle + confirm + AWS retry bound
                  /\ modeFlips' = IF stableAmbient THEN modeFlips + 1 ELSE 1
                  /\ stableAmbient' = TRUE
                  /\ UNCHANGED ambient
              ELSE
                  /\ darkStreak' = IF darkStreak < EnterDarkStreak THEN darkStreak + 1 ELSE EnterDarkStreak
                  /\ cooldown' = nextCd
                  /\ lastCycleSec' = 10
                  /\ stableAmbient' = TRUE
                  /\ UNCHANGED <<ambient, mode, expStep, modeFlips>>
          ELSE
              /\ darkStreak' = 0
              /\ cooldown' = nextCd
              /\ lastCycleSec' = 10
              /\ stableAmbient' = TRUE
              /\ UNCHANGED <<ambient, mode, expStep, modeFlips>>

\* One scheduled detection cycle in Night Mode (manual exposure ladder).
NightCycle ==
    /\ mode = "night"
    /\ LET b == Brightness(ambient, expStep)
           nextCd == IF cooldown > 0 THEN cooldown - 1 ELSE 0
       IN IF b >= NightBlowout THEN
              \* Lights turned on: immediate exit back to Day Mode (fast 33ms drain ~0.2s)
              /\ mode' = "day"
              /\ expStep' = 0
              /\ darkStreak' = 0
              /\ cooldown' = 2
              /\ lastCycleSec' = 35
              /\ modeFlips' = IF stableAmbient THEN modeFlips + 1 ELSE 1
              /\ stableAmbient' = TRUE
              /\ UNCHANGED ambient
          ELSE IF b < NightTargetLo /\ expStep < MaxStep THEN
              \* Too dim: step exposure up by 1 rung
              /\ expStep' = expStep + 1
              /\ cooldown' = nextCd
              /\ lastCycleSec' = 60   \* worst case settling into 12 s exposure
              /\ stableAmbient' = TRUE
              /\ UNCHANGED <<ambient, mode, darkStreak, modeFlips>>
          ELSE IF b > NightTargetHi /\ expStep > 1 THEN
              \* Too bright (e.g. dawn brightening): step exposure down by 1 rung
              /\ expStep' = expStep - 1
              /\ cooldown' = nextCd
              /\ lastCycleSec' = 45
              /\ stableAmbient' = TRUE
              /\ UNCHANGED <<ambient, mode, darkStreak, modeFlips>>
          ELSE IF b > NightTargetHi /\ expStep = 1 /\ cooldown = 0 THEN
              \* Even shortest night rung (0.25 s) is too bright -> return to Day auto
              /\ mode' = "day"
              /\ expStep' = 0
              /\ darkStreak' = 0
              /\ cooldown' = 2
              /\ lastCycleSec' = 25
              /\ modeFlips' = IF stableAmbient THEN modeFlips + 1 ELSE 1
              /\ stableAmbient' = TRUE
              /\ UNCHANGED ambient
          ELSE
              \* In target band [6, 9] or at pitch-black max rung: steady state (zero settle!)
              /\ cooldown' = nextCd
              /\ lastCycleSec' = 30
              /\ stableAmbient' = TRUE
              /\ UNCHANGED <<ambient, mode, expStep, darkStreak, modeFlips>>

Next ==
    \/ DayCycle
    \/ NightCycle
    \/ \E a \in 0..9 : AmbientChange(a)

Spec == Init /\ [][Next]_vars

\* SAFETY INVARIANT 1: Never oscillate (>1 mode flip) under constant ambient light!
NoOscillation ==
    modeFlips <= 1

\* SAFETY INVARIANT 2: Cycle duration always stays far below systemd WatchdogSec (600 s).
WatchdogSafe ==
    lastCycleSec < 120
=============================================================================
