-- energy_fleet_status() exactly as committed in onemobility-Eclass
-- supabase/patch_121_gps_rpm_tyre_ratio.sql (the latest definition in that repo).
-- Kept here only so tests/test_parity.py can run the real function beside the
-- Python port in nano/features.py. Do not edit: re-copy it when the patch changes.

-- Fleet status: D1 overspeed + D2 tyre (energy CUSUM AND GPS/RPM drop) + D3 overload.
create or replace function public.energy_fleet_status()
returns jsonb language plpgsql security definer set search_path to 'public' as $fn$
declare
  v_out jsonb := '[]'::jsonb;
  v_floor numeric; v_rfloor constant numeric := 0.3;   -- ratio sigma floor
  v_k constant numeric := 0.5; v_h constant numeric := 5.0;
  v_min_days constant int := 6; v_min_trips constant int := 20;
  v_over_frac constant numeric := 0.05; v_exc_s constant int := 90;
  r record;
  v_series numeric[]; v_rseries numeric[]; v_days int; v_trips int;
  v_m0 numeric; v_mad numeric; v_sig numeric; v_z numeric;
  v_s numeric; v_peak numeric; v_alarm boolean;
  v_rm0 numeric; v_rmad numeric; v_rsig numeric; v_rz numeric; v_rdrop numeric;
  v_rs numeric; v_rpeak numeric; v_ralarm boolean; v_rlast numeric;
  v_riders int; v_whpkm numeric; v_cur numeric; v_last numeric;
  v_over numeric; v_exc int; v_d3_hits int;
  v_ready boolean; v_d1 text; v_d2 text; v_d2e text; v_d2r text; v_d3 text;
  v_status text; v_verdict text; v_parts text[]; v_val numeric; i int;
begin
  if current_user not in ('postgres','service_role') and not is_admin() then
    raise exception 'admin only'; end if;

  select greatest(2.5, coalesce(round((1.4826 * percentile_cont(0.5) within group (
             order by abs(resid_whpkm - (select percentile_cont(0.5) within group (order by resid_whpkm)
                                           from vehicle_energy_daily where day > current_date - 30))
           ))::numeric, 2), 2.5)) into v_floor
  from vehicle_energy_daily where day > current_date - 30 and resid_whpkm is not null;

  for r in select distinct plate from vehicle_energy_daily where day > current_date - 30 order by plate
  loop
    select array_agg(resid_whpkm order by day), count(*) filter (where resid_whpkm is not null),
           coalesce(sum(trips),0)
      into v_series, v_days, v_trips
    from vehicle_energy_daily where plate=r.plate and day>current_date-30 and resid_whpkm is not null;

    select array_agg(speed_rpm_ratio order by day) into v_rseries
    from vehicle_energy_daily where plate=r.plate and day>current_date-30 and speed_rpm_ratio is not null;

    -- FIX: latest day that actually has energy (not a GPS-only overspeed row)
    select whpkm, avg_current_a into v_whpkm, v_cur
    from vehicle_energy_daily where plate=r.plate and whpkm is not null order by day desc limit 1;

    -- D1 overspeed (latest day's GPS metrics)
    select over_lim_frac, max_excursion_s into v_over, v_exc
    from vehicle_energy_daily where plate=r.plate order by day desc limit 1;
    if coalesce(v_over,0) > v_over_frac or coalesce(v_exc,0) >= v_exc_s then v_d1:='flag';
    elsif coalesce(v_over,0) > 0 or coalesce(v_exc,0) > 0 then v_d1:='watch';
    else v_d1:='ok'; end if;

    -- D2r: GPS/RPM ratio DROP (tyre pressure). Downward drift only.
    v_d2r := 'warming'; v_rdrop := null; v_rz := null; v_rlast := null;
    if v_rseries is not null and array_length(v_rseries,1) >= v_min_days then
      select percentile_cont(0.5) within group (order by uv) into v_rm0 from unnest(v_rseries) as t(uv);
      select percentile_cont(0.5) within group (order by abs(uv-v_rm0)) into v_rmad from unnest(v_rseries) as t(uv);
      v_rsig := greatest(v_rfloor, round(1.4826*coalesce(v_rmad,0),3));
      v_rlast := v_rseries[array_length(v_rseries,1)];
      v_rz := round((v_rlast - v_rm0)/nullif(v_rsig,0), 2);
      v_rdrop := round((v_rm0 - v_rlast)/nullif(v_rm0,0)*100, 1);
      v_rs:=0;                                          -- lower-sided CUSUM (drops), CURRENT value
      foreach v_val in array v_rseries loop
        v_rs := greatest(0, v_rs + (v_rm0 - v_val) - v_k*v_rsig);
      end loop;
      if v_rs > v_h*v_rsig or coalesce(v_rz,0) <= -3 then v_d2r:='flag';
      elsif v_rs > 2.5*v_rsig or coalesce(v_rz,0) <= -2 then v_d2r:='watch';
      else v_d2r:='ok'; end if;
    end if;

    if v_series is null or v_days=0 then
      -- no energy: still report D1 + ratio
      v_status := case when v_d1='flag' or v_d2r='flag' then 'flag'
                       when v_d1='watch' or v_d2r='watch' then 'watch'
                       when v_d2r='ok' then 'ok' else 'warming' end;
      v_out := v_out || jsonb_build_object('plate',r.plate,'days',0,'trips',0,
        'whpkm',v_whpkm,'avg_current_a',v_cur,'resid_whpkm',null,'robust_z',null,
        'cusum',null,'cusum_h',null,'sigma',null,'distinct_riders',0,
        'over_lim_frac',v_over,'max_excursion_s',v_exc,
        'speed_rpm_ratio',v_rlast,'ratio_drop_pct',v_rdrop,'ratio_z',v_rz,
        'd1_status',v_d1,'d2_status',v_d2r,'d3_status','warming','status',v_status,
        'verdict', case when v_d2r='flag' then 'Tyre pressure low — GPS/RPM ratio down '||v_rdrop||'%'
                        when v_d1='flag' then 'Overspeeding — '||round(coalesce(v_over,0)*100,1)||'% over limit'
                        else 'Insufficient energy history' end);
      continue;
    end if;

    select percentile_cont(0.5) within group (order by uv) into v_m0 from unnest(v_series) as t(uv);
    select percentile_cont(0.5) within group (order by abs(uv-v_m0)) into v_mad from unnest(v_series) as t(uv);
    v_sig := greatest(v_floor, round(1.4826*coalesce(v_mad,0),2));
    v_last := v_series[array_length(v_series,1)];
    v_z := round((v_last - v_m0)/nullif(v_sig,0),2);
    v_s:=0;                                             -- energy CUSUM, CURRENT value
    foreach v_val in array v_series loop
      v_s := greatest(0, v_s + (v_val - v_m0) - v_k*v_sig);
    end loop;
    v_peak := v_s; v_alarm := (v_s > v_h*v_sig);
    v_d3_hits:=0;
    for i in greatest(1,array_length(v_series,1)-4)..array_length(v_series,1) loop
      if (v_series[i]-v_m0)/nullif(v_sig,0) > 2.0 then v_d3_hits:=v_d3_hits+1; end if;
    end loop;
    select count(distinct d2.rider_id) into v_riders
    from vehicle_distance_daily d2 join vehicles vv on vv.plate_number=r.plate
    where d2.vehicle_id=vv.id and d2.day>current_date-30 and d2.rider_id is not null;

    v_ready := (v_days>=v_min_days and v_trips>=v_min_trips);
    -- energy rolling-load component
    if not v_ready then v_d2e:='warming';
    elsif v_alarm then v_d2e:='flag';
    elsif v_peak>2.5*v_sig or coalesce(v_z,0)>=2.0 then v_d2e:='watch'; else v_d2e:='ok'; end if;
    -- D2 (tyre) = worst of the GPS/RPM ratio drop and the energy rolling-load
    v_d2 := case when 'flag' in (v_d2r,v_d2e) then 'flag'
                 when 'watch' in (v_d2r,v_d2e) then 'watch'
                 when v_d2r='ok' or v_d2e='ok' then 'ok' else 'warming' end;
    if not v_ready then v_d3:='warming';
    elsif v_d3_hits>=3 then v_d3:='flag'; elsif v_d3_hits>=2 then v_d3:='watch'; else v_d3:='ok'; end if;

    v_parts := array[]::text[];
    if v_d1='flag' then v_parts:=v_parts||('Overspeeding — '||round(coalesce(v_over,0)*100,1)||'% over 55, longest '||coalesce(v_exc,0)||'s over 60'); end if;
    if v_d2r='flag' then v_parts:=v_parts||('Tyre pressure low — GPS/RPM ratio down '||v_rdrop||'% (direct)'); end if;
    if v_d2e='flag' then v_parts:=v_parts||(case when coalesce(v_riders,0)>=2
         then 'Rolling load up '||round(v_peak/v_sig,1)||'σ, spans '||v_riders||' riders → mechanical (tyre/brake)'
         else 'Rolling load up '||round(v_peak/v_sig,1)||'σ — tyre pressure; could be load, confirm at handover' end); end if;
    if v_d3='flag' then v_parts:=v_parts||('Habitual overload — z>2 on '||v_d3_hits||' of 5 days (not per-shift)'); end if;

    if 'flag' in (v_d1,v_d2,v_d3) then v_status:='flag';
    elsif 'watch' in (v_d1,v_d2,v_d3) then v_status:='watch';
    elsif not v_ready then v_status:='warming'; else v_status:='ok'; end if;
    v_verdict := case when array_length(v_parts,1)>0 then array_to_string(v_parts,' · ')
                      when v_status='watch' then 'Trending — watch'
                      when v_status='warming' then 'Insufficient history — do not act' else 'Normal' end;

    v_out := v_out || jsonb_build_object('plate',r.plate,'days',v_days,'trips',v_trips,
      'whpkm',v_whpkm,'avg_current_a',v_cur,'resid_whpkm',v_last,'robust_z',v_z,
      'cusum',round(v_peak,2),'cusum_h',round(v_h*v_sig,2),'sigma',v_sig,'distinct_riders',coalesce(v_riders,0),
      'over_lim_frac',v_over,'max_excursion_s',v_exc,
      'speed_rpm_ratio',v_rlast,'ratio_drop_pct',v_rdrop,'ratio_z',v_rz,
      'd1_status',v_d1,'d2_status',v_d2,'d3_status',v_d3,'status',v_status,'verdict',v_verdict);
  end loop;
  return jsonb_build_object('sigma_floor',v_floor,'built_at',now(),'bikes',v_out);
end; $fn$;
