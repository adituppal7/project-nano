-- export_bike_days.sql — one row per bike per IST day: the raw daily facts.
--
-- Read-only. Run it through nano/export.py (Supabase Management API) or paste
-- it into the SQL editor. It returns facts only. Baselines, day-on-day
-- changes, streaks and the status are computed in nano/features.py, from rows
-- dated on or before the day being described, so the same code builds training
-- inputs from history and tonight's live input.
--
-- Privacy: no names, emails or phone numbers. The rider is an opaque key (a
-- 10-character md5 prefix of the rider id): enough to tell "same rider as
-- yesterday", not enough to identify anyone.
--
-- Window: 2026-08-01 to yesterday IST. Telemetry starts 2026-08-11 (first
-- Intellicar push batch); the ten days before it carry distance only and exist
-- so the first telemetry days already have a 7-day km average. Trim them from
-- the corpus with `nano.features --from 2026-08-11`. Today is left out because
-- its rollups are incomplete until the 19:45 IST energy job.
--
-- A row exists for a bike-day when the bike was on rent OR any source has data
-- for it. On-rent days with no data at all are kept on purpose: "the tracker
-- went quiet" is one of the hard days the corpus needs.
--
-- Sources, and which figure each one owns:
--   vehicle_distance_daily   km (odometer, pull path — the figure the ops report uses)
--   vehicle_telemetry_daily  sample counts, active minutes, temperatures, fault events
--   vehicle_energy_daily     Wh/km, residual, current, overspeed, GPS/RPM ratio
--   vehicle_maintenance      days since the last periodic/inspection service
--   tickets                  tickets open at the end of that day, with their categories
--   rentals / riders         who had the bike, since when, and whether they are a tester
--   payment_schedule         rent: days the oldest unpaid due was overdue at the end of the day

with params as (
  select date '2026-08-01'                                  as d_from,
         (now() at time zone 'Asia/Kolkata')::date - 1      as d_to
),
bikes as (
  select v.id, v.fleet_code, v.plate_number as plate
  from vehicles v
  where v.deleted_at is null
),
days as (
  select b.id as vehicle_id, b.fleet_code, b.plate, g::date as day,
         -- end of that IST day, for "open at close of day" checks
         ((g::date + 1)::timestamp at time zone 'Asia/Kolkata') as day_end
  from bikes b
  cross join params p
  cross join generate_series(p.d_from, p.d_to, interval '1 day') g
),
-- The rental covering each bike-day. On a handover day two rentals overlap;
-- the one that started later is the rider who ends the day with the bike.
rent as (
  select distinct on (d.vehicle_id, d.day)
         d.vehicle_id, d.day, r.rider_id,
         (r.started_at at time zone 'Asia/Kolkata')::date as rent_start
  from days d
  join rentals r
    on r.vehicle_id = d.vehicle_id
   and (r.started_at at time zone 'Asia/Kolkata')::date <= d.day
   and (r.ended_at is null or (r.ended_at at time zone 'Asia/Kolkata')::date >= d.day)
  order by d.vehicle_id, d.day, r.started_at desc
)
select
  d.day,
  d.fleet_code,
  d.plate,

  -- who had the bike
  (rt.rider_id is not null)                                   as on_rent,
  left(md5(rt.rider_id::text), 10)                            as rider_key,
  coalesce(rd.is_tester, false)                               as rider_is_tester,
  d.day - rt.rent_start                                       as rider_tenure_days,
  -- the rider the distance feed attributes the day to (energy_fleet_status
  -- counts distinct riders from this column, so the parity port needs it)
  left(md5(vdd.rider_id::text), 10)                           as vdd_rider_key,

  -- distance
  vdd.distance_km::float8                                     as km,

  -- telemetry rollup
  vtd.gps_samples,
  vtd.can_samples,
  vtd.active_minutes,
  vtd.max_speed_kmph::float8                                  as max_speed_kmph,
  vtd.max_motor_temp_c::float8                                as max_motor_temp_c,
  vtd.max_controller_temp_c::float8                           as max_controller_temp_c,
  vtd.fault_events,

  -- energy / overspeed / tyre ratio (three rollups write into this one table,
  -- so a row can hold any subset of them)
  (ved.plate is not null)                                     as energy_row,
  ved.trips,
  ved.moving_km::float8                                       as moving_km,
  ved.whpkm::float8                                           as whpkm,
  ved.resid_whpkm::float8                                     as resid_whpkm,
  ved.avg_current_a::float8                                   as avg_current_a,
  ved.over_lim_frac::float8                                   as over_lim_frac,
  ved.max_excursion_s,
  ved.speed_rpm_ratio::float8                                 as speed_rpm_ratio,

  -- servicing as it stood on that day
  (select d.day - max(m.serviced_at)
     from vehicle_maintenance m
    where m.vehicle_id = d.vehicle_id
      and m.service_type in ('periodic', 'inspection')
      and m.serviced_at <= d.day)                             as days_since_service,
  (select d.day - max(m.serviced_at)
     from vehicle_maintenance m
    where m.vehicle_id = d.vehicle_id
      and m.service_type = 'repair'
      and m.serviced_at <= d.day)                             as days_since_repair,

  -- tickets as they stood at the end of that day
  tk.open_tickets,
  tk.open_ticket_types,
  tk.open_ticket_top_priority,
  tk.tickets_opened_today,

  -- rent as it stood at the end of that day: the oldest due before that day not
  -- yet paid by its end. Approximate on purpose: a postponed due keeps only its
  -- latest due date, and a due settled without a payment row counts as paid.
  rn.rent_overdue_days,
  rn.rent_dues_open

from days d
left join rent rt                    on rt.vehicle_id = d.vehicle_id and rt.day = d.day
left join riders rd                  on rd.id = rt.rider_id
left join vehicle_distance_daily vdd on vdd.vehicle_id = d.vehicle_id and vdd.day = d.day
left join vehicle_telemetry_daily vtd on vtd.plate = d.plate and vtd.day = d.day
left join vehicle_energy_daily ved   on ved.plate = d.plate and ved.day = d.day
left join lateral (
  select
    count(*) filter (where t.is_open)                                   as open_tickets,
    coalesce(jsonb_agg(distinct t.category::text)
               filter (where t.is_open), '[]'::jsonb)                   as open_ticket_types,
    (max(t.priority) filter (where t.is_open))::text                    as open_ticket_top_priority,
    count(*) filter (where (t.opened_at at time zone 'Asia/Kolkata')::date = d.day)
                                                                        as tickets_opened_today
  from (
    select tk.category, tk.priority, tk.opened_at,
           tk.opened_at < d.day_end
           and coalesce(tk.resolved_at, tk.closed_at,
                        case when tk.status in ('resolved', 'closed') then tk.updated_at end,
                        'infinity'::timestamptz) >= d.day_end            as is_open
    from tickets tk
    where tk.opened_at < d.day_end
      and (tk.vehicle_id = d.vehicle_id
           or (tk.vehicle_id is null and tk.rider_id = rt.rider_id))
  ) t
) tk on true
left join lateral (
  select
    case when rt.rider_id is null then null
         else coalesce(max(d.day - s.due_date) filter (where s.open_at_day_end), 0) end  as rent_overdue_days,
    case when rt.rider_id is null then null
         else count(*) filter (where s.open_at_day_end) end                                as rent_dues_open
  from (
    select s.due_date,
           not coalesce(s.paid and coalesce(p.completed_at, p.created_at, '-infinity'::timestamptz)
                                   < d.day_end, false)                                  as open_at_day_end
    from payment_schedule s
    left join payments p on p.id = s.paid_payment_id
    where s.rider_id = rt.rider_id
      and s.due_date < d.day
  ) s
) rn on true
where rt.rider_id is not null
   or vdd.vehicle_id is not null
   or vtd.plate is not null
   or ved.plate is not null
order by d.day, d.fleet_code;
