# RailwayGuard

From this directory, run `docker compose up --build -d` and `docker compose ps`. Open the dashboard at [http://127.0.0.1:8501](http://127.0.0.1:8501). The dashboard is the published service. Detection and incidents communicate over the Compose network.

If another app already uses `127.0.0.1:8501`, set `RAILWAYGUARD_BIND_ADDRESS=127.0.0.2` in your local `.env` and open [http://127.0.0.2:8501](http://127.0.0.2:8501).

Set `RAILWAYGUARD_TIMEZONE` in the local `.env` to use the station's time zone for dashboard and incident timestamps. The default is UTC.

Choose a bundled video from the feed selector or upload one in **Video Library**, then press **Start**. Detection returns annotated frames, counts, and progress. Use **Incident History** to view evidence and **Analytics and Reports** to export CSV and PDF reports.

Compose shares `railway_videos/` and `zone_config/` between the dashboard and detection. A standard Docker Desktop container can process files. Webcam use requires passing a camera device through to the containers.

The `incident-data` volume holds incident history, snapshots, and reports. On first start, the incidents service imports the existing local history, available snapshots, and reports from read-only mounts. The volume is retained across restarts and ordinary `docker compose down`.

To enable Telegram, set `TELEGRAM_TOKEN` and `TELEGRAM_CHAT_ID` in a local `.env` file or the host environment. To apply changed credentials, run `docker compose up -d --force-recreate incidents`. Use **Settings** to test the connection and toggle alert dispatch for the dashboard session.
