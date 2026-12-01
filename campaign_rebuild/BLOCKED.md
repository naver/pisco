# BLOCKED — campaign rebuild (rewritten 2026-12-01 19:30 wake). The owner answered question 1 (budget: yes, 225 GPU-h) and question 2 (arm L keeps a refusal label whose gold is also a refusal: yes); both applied. One question left; nothing below stops a running job.

## 3. The account's usage limit held this loop for 24 hours
In plain words: if you move this loop (or the chats that share its login) to a login slot with room, planned jobs stop waiting a day for a wake; it costs nothing.

**What.** The tick reports "the login's usage limit held this loop for 23.5 h (100 % of the window)". The four jobs planned at 2026-11-30 19:00 were submitted only at 2026-12-01 19:00 (gripe 674e0b85 +1). The trainings were not affected.

**Recommendation.** `cc-team usage`, then `cc-team <slot> /beegfs/scratch/user/hdejean/pisco` for a slot with room. Only you can do this (it is under `~/.claude`).
