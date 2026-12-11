#!/bin/bash
set -e

psql -v ON_ERROR_STOP=1 --username "$POSTGRES_USER" --dbname "$POSTGRES_DB" <<-EOSQL
    CREATE ROLE analyst_reader LOGIN PASSWORD '${READONLY_PASSWORD}';

    GRANT CONNECT ON DATABASE ${POSTGRES_DB} TO analyst_reader;
    GRANT USAGE ON SCHEMA public TO analyst_reader;
    GRANT SELECT ON ALL TABLES IN SCHEMA public TO analyst_reader;
    ALTER DEFAULT PRIVILEGES IN SCHEMA public GRANT SELECT ON TABLES TO analyst_reader;

    ALTER ROLE analyst_reader SET statement_timeout = '10s';
    ALTER ROLE analyst_reader SET default_transaction_read_only = on;
EOSQL