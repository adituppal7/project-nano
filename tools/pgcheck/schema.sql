-- The slice of the One Mobility schema that sql/export_bike_days.sql and
-- energy_fleet_status() read. Column names and types copied from
-- onemobility-Eclass supabase/schema.sql, patch_007, patch_103, patch_116/118/121.
-- Only for running the real SQL offline in PGlite; not a migration.

create type ticket_category as enum ('battery', 'brake', 'breakdown', 'tyre', 'electrical', 'other');
create type ticket_status   as enum ('open', 'assigned', 'in_progress', 'resolved', 'closed');
create type ticket_priority as enum ('low', 'medium', 'high', 'critical');

create table vehicles (
  id           uuid primary key,
  fleet_code   text not null,
  plate_number text unique not null,
  deleted_at   timestamptz
);

create table riders (
  id        uuid primary key,
  is_tester boolean not null default false
);

create table rentals (
  id         uuid primary key default gen_random_uuid(),
  rider_id   uuid not null references riders(id),
  vehicle_id uuid not null references vehicles(id),
  started_at timestamptz not null,
  ended_at   timestamptz
);

create table vehicle_distance_daily (
  id          uuid primary key default gen_random_uuid(),
  vehicle_id  uuid not null references vehicles(id),
  rider_id    uuid references riders(id),
  day         date not null,
  distance_km numeric(8,2) not null default 0,
  unique (vehicle_id, day)
);

create table vehicle_telemetry_daily (
  plate                 text not null,
  day                   date not null,
  rider_id              uuid,
  gps_samples           integer not null default 0,
  can_samples           integer not null default 0,
  active_minutes        integer not null default 0,
  distance_km           numeric,
  max_speed_kmph        numeric,
  avg_moving_speed_kmph numeric,
  max_motor_temp_c      numeric,
  max_controller_temp_c numeric,
  min_battery_voltage_v numeric,
  avg_battery_voltage_v numeric,
  fault_events          integer not null default 0,
  primary key (plate, day)
);

create table vehicle_energy_daily (
  plate           text not null,
  day             date not null,
  trips           int  not null default 0,
  moving_km       numeric,
  gross_wh        numeric,
  whpkm           numeric,
  resid_whpkm     numeric,
  avg_current_a   numeric,
  updated_at      timestamptz not null default now(),
  over_lim_frac   numeric,
  max_excursion_s int,
  speed_rpm_ratio numeric,
  primary key (plate, day)
);

create table vehicle_maintenance (
  id           uuid primary key default gen_random_uuid(),
  vehicle_id   uuid not null references vehicles(id),
  service_type text not null,
  serviced_at  date not null
);

create table tickets (
  id          uuid primary key default gen_random_uuid(),
  rider_id    uuid not null references riders(id),
  vehicle_id  uuid references vehicles(id),
  category    ticket_category not null,
  priority    ticket_priority not null default 'medium',
  status      ticket_status not null default 'open',
  opened_at   timestamptz not null default now(),
  resolved_at timestamptz,
  closed_at   timestamptz,
  updated_at  timestamptz not null default now()
);

-- rent status (sql/export_bike_days.sql, 2026-10-22): the columns the export reads
create table payments (
  id           uuid primary key default gen_random_uuid(),
  rider_id     uuid not null references riders(id),
  amount       numeric(10,2) not null default 0,
  completed_at timestamptz,
  created_at   timestamptz not null default now()
);

create table payment_schedule (
  id              uuid primary key default gen_random_uuid(),
  rider_id        uuid not null references riders(id),
  due_amount      numeric(10,2) not null default 0,
  due_date        date not null,
  paid            boolean not null default false,
  paid_payment_id uuid references payments(id),
  created_at      timestamptz not null default now()
);

-- energy_fleet_status() checks this; PGlite runs as postgres, so it is never true-needed.
create function is_admin() returns boolean language sql as 'select false';
