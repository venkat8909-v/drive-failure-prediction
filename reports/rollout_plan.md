# Rollout Plan

## Shadow mode
Run the new model alongside the current one without acting on its output. Compare its daily ranked list and recall against the live model for 1-2 weeks.

## Canary
Apply the new model's recommendations to a small subset of datacenters or vaults. Monitor recall, precision and alert volume before expanding.

## Full rollout
Switch all datacenters to the new model once canary metrics match or beat shadow-mode expectations.

## Rollback
Keep the previous model and its frozen threshold available at all times. If recall drops or alerts spike unexpectedly, revert to the previous model immediately.
