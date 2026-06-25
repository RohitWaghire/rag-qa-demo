# Project Nimbus — Internal FAQ

## Overview
Project Nimbus is a fictional internal tool used to demonstrate this retrieval-augmented
Q&A demo. It schedules and tracks nightly data-sync jobs across regional servers.

## Sync schedule
Nightly syncs run at 02:00 UTC. Each region (US, EU, APAC) syncs sequentially, and a full
run typically completes in about 40 minutes. If a region fails, Nimbus retries it up to
three times before raising an alert.

## On-call and alerts
Alerts are sent to the #nimbus-oncall Slack channel and to PagerDuty. The on-call engineer
is expected to acknowledge a page within 15 minutes. Sev-1 incidents also notify the
engineering manager by phone.

## Data retention
Synced data is retained for 90 days in hot storage and then moved to cold archive, where it
is kept for a further 2 years before permanent deletion.

## Supported regions
Nimbus currently supports three regions: US (us-east-1), EU (eu-west-1), and APAC
(ap-southeast-1). A fourth region, South America, is planned but not yet available.
