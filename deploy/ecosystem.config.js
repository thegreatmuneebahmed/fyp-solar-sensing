// pm2 process for the server deployment. The Python server serves both the API and
// the built web app on one port. Started by scripts/deploy.sh.
const home = process.env.HOME;
const app = `${home}/solar-sensing`;

module.exports = {
  apps: [
    {
      name: "solar-sensing",
      cwd: app,
      script: `${app}/venv/bin/python`,
      args: "-m backend.server",
      interpreter: "none",
      env: {
        PORT: "3000",
        SOLAR_DB_PATH: `${app}/data/solar_sensing.db`,
        PYTHONUNBUFFERED: "1",
      },
      autorestart: true,
      restart_delay: 5000,
      max_restarts: 10,
      out_file: `${app}/logs/out.log`,
      error_file: `${app}/logs/error.log`,
      time: true,
    },
  ],
};
