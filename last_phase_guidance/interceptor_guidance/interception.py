"""Outcome assessment and recovery controllers."""
from __future__ import annotations
from collections import deque
from dataclasses import asdict,dataclass
import heapq
import math
import queue
import numpy as np
from scipy.spatial.transform import Rotation,Slerp


@dataclass(frozen=True)
class RecoveryCamera:
    """Camera calibration for own-attitude compensated bearing memory (FRD)."""
    fx: float
    fy: float
    cx: float
    cy: float
    width: int
    height: int

    def ray(self,uv):
        return np.array([1.,(uv[0]-self.cx)/self.fx,(uv[1]-self.cy)/self.fy])

    def project(self,ray):
        if ray[0]<=1e-8:raise ValueError("Ray behind camera")
        return np.array([self.cx+self.fx*ray[1]/ray[0],self.cy+self.fy*ray[2]/ray[0]])


@dataclass(frozen=True)
class ContactConfig:
    width: int=1456
    height: int=1088
    track_s: float=.4
    bbox_gap_s: float=.3
    growth_window_s: float=.6
    min_size: float=.04
    growth_ratio: float=1.5
    approach_memory_s: float=2.
    exit_radius: float=.65
    exit_memory_s: float=1.5
    loss_s: float=.5
    accel_threshold_m_s2: float=50.
    gyro_threshold_rad_s: float=5.
    coincidence_s: float=.15
    contact_hold_s: float=3.
    imu_window_s: float=1.5
    imu_max_gap_s: float=.1
    imu_fresh_s: float=.08
    camera_fresh_s: float=.3

    def __post_init__(self):
        if any(not math.isfinite(v) or v<=0 for v in asdict(self).values()):
            raise ValueError('All parameters must be finite and positive')
        if self.growth_ratio<=1 or self.exit_radius>=1:
            raise ValueError('Invalid growth ratio or exit radius')


class ContactObserver:
    def __init__(self,config=ContactConfig()):
        self.c=config
        self.last_t=None
        self.last_frame=None
        self.last_bbox=None
        self.track_start=None
        self.boxes=deque()
        self.approach_t=self.exit_t=self.contact_t=None
        self.imu=deque()
        self.last_stamp=None
        self.strong_accel=self.strong_gyro=None

    def _time(self,t):
        if not math.isfinite(t) or (self.last_t is not None and t<self.last_t):
            raise ValueError('Nonmonotonic event time')
        self.last_t=t

    def bbox(self,t,box):
        self._time(t);self.last_frame=t;c=self.c
        valid=(box is not None and len(box)==4 and all(math.isfinite(v) for v in box)
               and 0<=box[0]<box[2]<=c.width and 0<=box[1]<box[3]<=c.height)
        if not valid:return
        if self.last_bbox is None or t-self.last_bbox>c.bbox_gap_s:
            self.track_start=t;self.boxes.clear()
            self.approach_t=self.exit_t=None
        self.last_bbox=t
        size=math.sqrt((box[2]-box[0])*(box[3]-box[1])/(c.width*c.height))
        radius=max(abs((box[0]+box[2])/c.width-1),abs((box[1]+box[3])/c.height-1))
        clipped=min(box[0],box[1],c.width-box[2],c.height-box[3])<=2
        self.boxes.append((t,size,radius))
        while len(self.boxes)>1 and self.boxes[1][0]<=t-c.growth_window_s:self.boxes.popleft()
        old=self.boxes[0];dt=t-old[0]
        # Clipped centroid/size cannot create approach evidence.
        if (not clipped and t-self.track_start>=c.track_s
                and dt>=c.growth_window_s*.8 and size>=c.min_size
                and size/old[1]>=c.growth_ratio):self.approach_t=t
        near=self.approach_t is not None and t-self.approach_t<=c.approach_memory_s
        if near and radius>=c.exit_radius and radius>old[2]:self.exit_t=t

    def imu_sample(self,t,stamp,accel,gyro,valid=True):
        self._time(t);c=self.c
        good=(valid and all(math.isfinite(v) for v in (stamp,accel,gyro)) and stamp>0
              and accel>=0 and gyro>=0 and (self.last_stamp is None or stamp>self.last_stamp))
        self.imu.append((t,good))
        while self.imu and self.imu[0][0]<t-c.imu_window_s-1:self.imu.popleft()
        if not good:
            self.strong_accel=self.strong_gyro=None
            self.last_stamp=stamp if math.isfinite(stamp) and stamp>0 else None
            return
        self.last_stamp=stamp
        if accel>=c.accel_threshold_m_s2:self.strong_accel=(t,stamp)
        if gyro>=c.gyro_threshold_rad_s:self.strong_gyro=(t,stamp)
        if self.strong_accel is None or self.strong_gyro is None:return
        at,astamp=self.strong_accel;gt,gstamp=self.strong_gyro
        near=self.approach_t is not None and 0<=t-self.approach_t<=c.approach_memory_s
        # Both host and sensor clock coincidence limits; do not join a stale peak.
        coincident=(abs(astamp-gstamp)*1e-6<=c.coincidence_s
                    and abs(at-gt)<=c.coincidence_s and t-min(at,gt)<=c.coincidence_s)
        if near and coincident and (self.contact_t is None or t-self.contact_t>c.contact_hold_s):
            self.contact_t=t

    def quality(self,t):
        c=self.c;start=t-c.imu_window_s
        past=[s for s in self.imu if s[0]<=t]
        if not past or t-past[-1][0]>c.imu_fresh_s:return 'IMU_MISSING_OR_STALE'
        before=[s for s in past if s[0]<=start]
        if not before:return 'IMU_WINDOW_INCOMPLETE'
        selected=[before[-1]]+[s for s in past if s[0]>start]
        if any(not good for _,good in selected):return 'IMU_INVALID_SAMPLE'
        if any(b[0]-a[0]>c.imu_max_gap_s for a,b in zip(selected,selected[1:])):
            return 'IMU_GAP'
        return 'OK'

    def classify(self,t):
        self._time(t);c=self.c
        age=None if self.last_bbox is None else t-self.last_bbox
        quality=self.quality(t)
        state='UNKNOWN';reason='NO_OUTCOME_EVIDENCE'
        if self.contact_t is not None and 0<=t-self.contact_t<=c.contact_hold_s:
            state='SUSPECTED_CONTACT';reason='RECENT_APPROACH_AND_ACCEL_GYRO_IMPULSE'
        elif self.last_frame is None or t-self.last_frame>c.camera_fresh_s:
            reason='CAMERA_STREAM_STALE'
        elif age is not None and age>=c.loss_s:
            near=self.approach_t is not None and 0<=t-self.approach_t<=c.approach_memory_s
            exit_seen=self.exit_t is not None and 0<=t-self.exit_t<=c.exit_memory_s
            if near and exit_seen and quality=='OK':
                state='SUSPECTED_MISS';reason='APPROACH_EXIT_LOSS_WITHOUT_IMPULSE'
            elif quality!='OK':reason=quality
            else:reason='LOSS_WITH_INSUFFICIENT_VISUAL_EVIDENCE'
        return dict(t=t,state=state,reason=reason,imu_quality=quality,bbox_age_s=age,
                    approach_t=self.approach_t,exit_t=self.exit_t,contact_t=self.contact_t,
                    experimental=1,command_sent=0)


@dataclass(frozen=True)
class BrakeConfig:
    decel_m_s2: float=2.
    stop_speed_m_s: float=.5
    stop_confirm_s: float=1.
    max_brake_s: float=25.
    telemetry_age_s: float=.3
    period_s: float=.05
    max_step_s: float=.1
    reorder_s: float=.05
    rpc_timeout_s: float=1.

    def __post_init__(self):
        if any(not math.isfinite(v) or v<=0 for v in self.__dict__.values()):
            raise ValueError('Brake parameters must be finite and positive')
        if not .5<=self.decel_m_s2<=3 or not .1<=self.stop_speed_m_s<=.7:
            raise ValueError('Experimental braking bounds exceeded')
        if self.reorder_s>=.1 or self.max_brake_s<5:
            raise ValueError('Invalid reorder/timeout')


class RecoveryFault(RuntimeError):pass


@dataclass(frozen=True)
class GuidanceResume:
    image_start_t: float


class BrakeController:
    def __init__(self,config,t,velocity,yaw):
        self.c=config;self.start=self.previous=t
        self.velocity=np.asarray(velocity,dtype=float).copy()
        if self.velocity.shape!=(3,) or not np.all(np.isfinite(self.velocity)) or not math.isfinite(yaw):
            raise RecoveryFault('INVALID_BRAKE_SEED')
        self.yaw=float(yaw);self.stable_since=None;self.anchor=None

    def step(self,t,measured_velocity,position):
        c=self.c
        velocity=np.asarray(measured_velocity,dtype=float);position=np.asarray(position,dtype=float)
        if (velocity.shape!=(3,) or position.shape!=(3,) or not np.all(np.isfinite(velocity))
                or not np.all(np.isfinite(position))):raise RecoveryFault('INVALID_OWN_STATE')
        if t<self.previous:raise RecoveryFault('NONMONOTONIC_CONTROL_TIME')
        if self.anchor is not None:return 'HOLD_POSITION',self.anchor.copy()
        dt=min(t-self.previous,c.max_step_s);self.previous=t
        speed=float(np.linalg.norm(self.velocity))
        self.velocity*=max(0.,1-c.decel_m_s2*dt/speed) if speed>0 else 0.
        if np.linalg.norm(self.velocity)<=.05 and np.linalg.norm(velocity)<=c.stop_speed_m_s:
            if self.stable_since is None:self.stable_since=t
            if t-self.stable_since>=c.stop_confirm_s:
                self.anchor=position.copy()
                return 'HOLD_POSITION',self.anchor.copy()
        else:self.stable_since=None
        if t-self.start>c.max_brake_s:raise RecoveryFault('BRAKING_TIMEOUT')
        return 'BRAKING',self.velocity.copy()


class LiveMonitor:
    def __init__(self,config,reorder_s,log,on_bbox=None,on_reset=None,loss_stop_s=None):
        if loss_stop_s is not None and (not math.isfinite(loss_stop_s) or loss_stop_s<.5):
            raise ValueError('Invalid target-loss braking delay')
        self.config=config;self.reorder_s=reorder_s;self.log=log;self.on_bbox=on_bbox;self.on_reset=on_reset
        self.loss_stop_s=loss_stop_s
        self.detector=ContactObserver(config);self.queue=queue.Queue(maxsize=20000)
        self.pending=[];self.sequence=0;self.overflow=False
        self.contact_seen=False;self.last_state=None

    def feed(self,t,kind,value):
        try:self.queue.put_nowait((t,kind,value))
        except queue.Full:self.overflow=True

    def imu(self,row):
        self.feed(row['imu_rx_t_s'],0,(row['imu_timestamp_us'],
            row['accel_norm_m_s2'] if row['accel_norm_m_s2']!='' else 0.,
            row['gyro_norm_rad_s'] if row['gyro_norm_rad_s']!='' else 0.,
            bool(row['values_valid']) and row['timestamp_status'] in ('FIRST','OK')))

    def poll(self,now):
        cutoff=now-self.reorder_s
        while True:
            try:t,kind,value=self.queue.get_nowait()
            except queue.Empty:break
            self.sequence+=1;heapq.heappush(self.pending,(t,kind,self.sequence,value))
        reset_reason=None
        if self.overflow:
            self.pending.clear();self.detector=ContactObserver(self.config);self.overflow=False
            reset_reason='EVENT_QUEUE_OVERFLOW'
            if self.on_reset is not None:self.on_reset(reset_reason)
        while self.pending and self.pending[0][0]<=cutoff:
            t,kind,_,value=heapq.heappop(self.pending)
            if self.detector.last_t is not None and t<self.detector.last_t:
                self.detector=ContactObserver(self.config);reset_reason='LATE_EVENT_RESET'
                if self.on_reset is not None:self.on_reset(reset_reason)
            if kind==0:self.detector.imu_sample(t,*value)
            else:
                self.detector.bbox(t,value)
                if self.on_bbox is not None:self.on_bbox(t,value)
            event=self.detector.classify(t)
            if event['state']=='SUSPECTED_CONTACT':self.contact_seen=True
        if self.detector.last_t is not None and cutoff<self.detector.last_t:
            raise RecoveryFault('MONITOR_CLOCK_ERROR')
        row=self.detector.classify(cutoff)
        if row['state']=='SUSPECTED_CONTACT':self.contact_seen=True
        if reset_reason:
            row.update(state='UNKNOWN',reason=reset_reason)
        row.update(processed_t_s=now,contact_inhibit=int(self.contact_seen))
        self.log.write(**row)
        if row['state']!=self.last_state:
            print('[RECOVERY_DETECT] %s: %s'%(row['state'],row['reason']),flush=True)
            self.last_state=row['state']
        return row

    def target_loss_reason(self,now):
        # A control fallback, NOT evidence of a missed intercept. Require prior
        # sustained tracking and a live camera sending empty observations.
        d=self.detector;t=now-self.reorder_s
        if (self.loss_stop_s is not None and d.last_bbox is not None
                and d.track_start is not None and d.last_bbox-d.track_start>=self.config.track_s
                and t-d.last_bbox>=self.loss_stop_s and d.last_frame is not None
                and 0<=t-d.last_frame<=self.config.camera_fresh_s):
            return 'TRACKED_TARGET_LOST_BRAKE_WITHOUT_MISS_CONFIRMATION'
        return None

    def rearm_tracking(self):
        # Forget old miss/approach evidence only. Preserve contact inhibition,
        # the IMU window, queue ordering, and camera health across handback.
        d=self.detector
        d.last_bbox=d.track_start=d.approach_t=d.exit_t=None
        d.boxes.clear()


@dataclass(frozen=True)
class ArcConfig:
    vertical_accel_m_s2: float=1.5
    vertical_speed_m_s: float=1.5
    altitude_kp: float=.8
    height_tolerance_m: float=.35
    max_height_error_m: float=3.
    vertical_stop_speed_m_s: float=.3
    vertical_stop_confirm_s: float=.3
    vertical_stop_timeout_margin_s: float=3.
    max_vertical_excursion_m: float=12.
    pre_hold_s: float=2.
    pre_hold_timeout_s: float=12.
    radius_m: float=12.
    speed_m_s: float=3.
    tangent_accel_m_s2: float=.8
    direction: str='left'
    xy_kp: float=.8
    max_xy_speed_m_s: float=3.5
    pause_error_m: float=2.
    abort_error_m: float=5.
    yaw_tolerance_deg: float=8.
    pause_yaw_deg: float=15.
    abort_yaw_deg: float=45.
    tracking_fault_s: float=1.
    arc_timeout_s: float=45.

    def __post_init__(self):
        if self.direction not in ('left','right'):raise ValueError('Arc direction must be left/right')
        if any(not math.isfinite(v) or v<=0 for k,v in asdict(self).items() if k!='direction'):
            raise ValueError('Arc values must be finite and positive')
        if not 8<=self.radius_m<=25 or not 1<=self.speed_m_s<=4:
            raise ValueError('Trial arc radius/speed bounds exceeded')
        if self.speed_m_s>self.max_xy_speed_m_s:
            raise ValueError('Reference speed exceeds command speed cap')
        if not self.height_tolerance_m<self.max_height_error_m or not self.pause_error_m<self.abort_error_m:
            raise ValueError('Invalid tracking tolerances')
        if not self.yaw_tolerance_deg<self.pause_yaw_deg<self.abort_yaw_deg:
            raise ValueError('Invalid yaw tolerances')
        if self.pre_hold_s>=self.pre_hold_timeout_s:raise ValueError('Hold timeout too short')
        if self.max_vertical_excursion_m<=self.max_height_error_m:
            raise ValueError('Vertical stopping envelope must exceed normal height tolerance')
        if self.vertical_stop_speed_m_s>=self.vertical_speed_m_s:
            raise ValueError('Vertical stop threshold must be below recovery speed')

    def validate(self,brake):
        if self.vertical_accel_m_s2>brake.decel_m_s2:
            raise ValueError('Vertical acceleration must fit total velocity-slew budget')
        peak=math.hypot(self.tangent_accel_m_s2,self.speed_m_s**2/self.radius_m)
        if peak>.8*brake.decel_m_s2:
            raise ValueError('Arc reference needs more acceleration reserve')
        if self.arc_timeout_s<HalfCircle([0,0,0],0,self).duration+5:
            raise ValueError('Arc timeout leaves no settling allowance')


def wrap(deg):return (deg+180)%360-180


def slew_velocity(previous,xy_target,z_target,dt,total_accel,vertical_accel):
    """Prioritize vertical correction within a SINGLE 3D acceleration budget."""
    previous=np.asarray(previous,dtype=float)
    dz=float(np.clip(z_target-previous[2],-vertical_accel*dt,vertical_accel*dt))
    xy_budget=math.sqrt(max(0.,(total_accel*dt)**2-dz**2))
    delta=np.asarray(xy_target,dtype=float)-previous[:2]
    length=float(np.linalg.norm(delta))
    if length>xy_budget and length>0:delta*=xy_budget/length
    return previous+np.array([delta[0],delta[1],dz])


class HalfCircle:
    def __init__(self,anchor,yaw,config):
        self.anchor=np.asarray(anchor,dtype=float).copy();self.yaw=float(yaw);self.c=config
        a=math.radians(yaw);self.forward=np.array([math.cos(a),math.sin(a)])
        self.right=np.array([-math.sin(a),math.cos(a)])
        self.sign=-1 if config.direction=='left' else 1
        self.distance=math.pi*config.radius_m
        self.peak_speed=min(config.speed_m_s,math.sqrt(self.distance*config.tangent_accel_m_s2))
        self.accel_time=self.peak_speed/config.tangent_accel_m_s2
        self.accel_distance=.5*config.tangent_accel_m_s2*self.accel_time**2
        self.cruise_time=max(0.,(self.distance-2*self.accel_distance)/self.peak_speed)
        self.duration=2*self.accel_time+self.cruise_time
        self.center=self.anchor[:2]+self.sign*config.radius_m*self.right

    def reference(self,t):
        c=self.c;t=max(0.,min(float(t),self.duration))
        if t<self.accel_time:
            distance=.5*c.tangent_accel_m_s2*t*t;speed=c.tangent_accel_m_s2*t
        elif t<self.accel_time+self.cruise_time:
            distance=self.accel_distance+self.peak_speed*(t-self.accel_time);speed=self.peak_speed
        else:
            remaining=self.duration-t
            distance=self.distance-.5*c.tangent_accel_m_s2*remaining**2
            speed=c.tangent_accel_m_s2*remaining
        angle=min(math.pi,max(0.,distance/c.radius_m))
        position=self.anchor.copy()
        position[:2]+=c.radius_m*(math.sin(angle)*self.forward+self.sign*(1-math.cos(angle))*self.right)
        tangent=math.cos(angle)*self.forward+self.sign*math.sin(angle)*self.right
        return position,speed*tangent,wrap(self.yaw+self.sign*math.degrees(angle)),math.degrees(angle)


class AltitudeArcController:
    def __init__(self,brake,arc,t,velocity,position,yaw,enable_arc=True):
        arc.validate(brake)
        self.b=brake;self.c=arc;self.enable_arc=enable_arc
        self.previous=self.start=self.phase_start=t
        self.velocity=np.asarray(velocity,dtype=float).copy()
        self.initial_position=np.asarray(position,dtype=float).copy()
        if (self.velocity.shape!=(3,) or self.initial_position.shape!=(3,)
                or not np.all(np.isfinite(np.r_[self.velocity,self.initial_position,yaw,t]))):
            raise RecoveryFault('INVALID_ALTITUDE_RECOVERY_SEED')
        self.down_target=float(position[2]);self.yaw=float(yaw)
        # Large incoming vertical speed needs a distinct zero-vertical-speed
        # phase before commanding a return to the takeover height. Freeze its
        # envelope ONCE from own measured velocity; it can never expand later.
        self.vertical_seed=float(self.velocity[2])
        self.vertical_stop_required=abs(self.vertical_seed)>arc.vertical_speed_m_s
        self.stop_duration=abs(self.vertical_seed)/arc.vertical_accel_m_s2
        self.stop_displacement=self.vertical_seed*abs(self.vertical_seed)/(2*arc.vertical_accel_m_s2)
        self.height_lower=-arc.max_height_error_m
        self.height_upper=arc.max_height_error_m
        if self.vertical_stop_required:
            self.height_lower+=min(0.,self.stop_displacement)
            self.height_upper+=max(0.,self.stop_displacement)
            if max(abs(self.height_lower),abs(self.height_upper))>arc.max_vertical_excursion_m:
                raise RecoveryFault('VERTICAL_STOP_ENVELOPE_LIMIT')
        self.stopping_envelope_active=self.vertical_stop_required
        self.phase='VERTICAL_BRAKING' if self.vertical_stop_required else 'ALT_BRAKING'
        self.stable_since=None;self.anchor=None
        self.path=None;self.active_time=0.;self.arc_start=None;self.bad_tracking_since=None

    def stable(self,t,condition,duration):
        if not condition:self.stable_since=None;return False
        if self.stable_since is None:self.stable_since=t
        return t-self.stable_since>=duration

    def change(self,phase,t):
        self.phase=phase;self.phase_start=t;self.stable_since=None

    def step(self,t,velocity,position,yaw):
        b,c=self.b,self.c
        v=np.asarray(velocity,dtype=float);p=np.asarray(position,dtype=float)
        if (v.shape!=(3,) or p.shape!=(3,) or not np.all(np.isfinite(np.r_[v,p,yaw,t]))):
            raise RecoveryFault('INVALID_OWN_STATE')
        if t<self.previous:raise RecoveryFault('NONMONOTONIC_CONTROL_TIME')
        dt=min(t-self.previous,b.max_step_s);self.previous=t
        height_error=float(p[2]-self.down_target)  # Positive means below target height.
        # Once back in the original band, latch the normal guard permanently.
        if self.stopping_envelope_active and self.phase!='VERTICAL_BRAKING' and abs(height_error)<=c.max_height_error_m:
            self.stopping_envelope_active=False
        lower=self.height_lower if self.stopping_envelope_active else -c.max_height_error_m
        upper=self.height_upper if self.stopping_envelope_active else c.max_height_error_m
        if not lower<=height_error<=upper:raise RecoveryFault('ALTITUDE_ERROR_LIMIT')
        z_target=float(np.clip(-c.altitude_kp*height_error,-c.vertical_speed_m_s,c.vertical_speed_m_s))
        debug=dict(height_target_d=self.down_target,height_error_m=height_error,
                   arc_progress_deg='',arc_ref_elapsed_s='',arc_paused=0,
                   reference_n='',reference_e='',reference_d=self.down_target,
                   xy_tracking_error_m='',yaw_error_deg=wrap(self.yaw-yaw),reference_speed_m_s='',
                   vertical_stop_displacement_m=self.stop_displacement if self.vertical_stop_required else 0.,
                   height_error_lower_m=lower,height_error_upper_m=upper,
                   stopping_envelope_active=int(self.stopping_envelope_active))
        if self.phase=='VERTICAL_BRAKING':
            self.velocity=slew_velocity(self.velocity,[0,0],0.,dt,b.decel_m_s2,c.vertical_accel_m_s2)
            ready=abs(self.velocity[2])<=.05 and abs(v[2])<=c.vertical_stop_speed_m_s
            if self.stable(t,ready,c.vertical_stop_confirm_s):
                self.change('ALT_BRAKING',t)
                # This tick already consumed its acceleration budget.
                return self.command('velocity',self.velocity,self.yaw,debug)
            if t-self.start>min(b.max_brake_s,self.stop_duration+c.vertical_stop_timeout_margin_s):
                raise RecoveryFault('VERTICAL_BRAKING_TIMEOUT')
            return self.command('velocity',self.velocity,self.yaw,debug)
        if self.phase=='ALT_BRAKING':
            self.velocity=slew_velocity(self.velocity,[0,0],z_target,dt,b.decel_m_s2,c.vertical_accel_m_s2)
            # Altitude feedback may remain nonzero inside the accepted height band.
            # Only the horizontal braking ramp must have reached zero here.
            ready=(np.linalg.norm(self.velocity[:2])<=.05 and np.linalg.norm(v)<=b.stop_speed_m_s
                   and abs(height_error)<=c.height_tolerance_m
                   and abs(wrap(self.yaw-yaw))<=c.yaw_tolerance_deg)
            if self.stable(t,ready,b.stop_confirm_s):
                self.anchor=np.array([p[0],p[1],self.down_target])
                self.change('PRE_ARC_HOLD' if self.enable_arc else 'HOLD_POSITION',t)
            elif t-self.start>b.max_brake_s:raise RecoveryFault('ALT_BRAKING_TIMEOUT')
            else:return self.command('velocity',self.velocity,self.yaw,debug)
        if self.phase in ('PRE_ARC_HOLD','HOLD_POSITION','FINAL_HOLD'):
            error=float(np.linalg.norm(p-self.anchor))
            debug.update(reference_n=self.anchor[0],reference_e=self.anchor[1],xy_tracking_error_m=float(np.linalg.norm(p[:2]-self.anchor[:2])))
            if self.phase!='PRE_ARC_HOLD':return self.command('position',self.anchor,self.yaw,debug)
            ready=(error<=.5 and np.linalg.norm(v)<=b.stop_speed_m_s
                   and abs(height_error)<=c.height_tolerance_m and abs(wrap(self.yaw-yaw))<=c.yaw_tolerance_deg)
            if self.stable(t,ready,c.pre_hold_s):
                self.path=HalfCircle(self.anchor,self.yaw,c)
                self.arc_start=t;self.active_time=0.;self.velocity=v.copy()
                self.change('ARC',t)
                dt=0.  # No velocity jump when leaving measured position hold.
            elif t-self.phase_start>c.pre_hold_timeout_s:raise RecoveryFault('PRE_ARC_HOLD_TIMEOUT')
            else:return self.command('position',self.anchor,self.yaw,debug)
        if self.phase in ('ARC','ARC_SETTLE'):
            if t-self.arc_start>c.arc_timeout_s:raise RecoveryFault('ARC_TIMEOUT')
            ref,feedforward,ref_yaw,angle=self.path.reference(self.active_time)
            xy_error=float(np.linalg.norm(ref[:2]-p[:2]));yaw_error=wrap(ref_yaw-yaw)
            bad=xy_error>c.abort_error_m or abs(yaw_error)>c.abort_yaw_deg
            if bad:
                if self.bad_tracking_since is None:self.bad_tracking_since=t
                if t-self.bad_tracking_since>=c.tracking_fault_s:raise RecoveryFault('ARC_TRACKING_LIMIT')
            else:self.bad_tracking_since=None
            paused=xy_error>c.pause_error_m or abs(yaw_error)>c.pause_yaw_deg
            if self.phase=='ARC':
                if not paused:self.active_time=min(self.path.duration,self.active_time+dt)
                ref,feedforward,ref_yaw,angle=self.path.reference(self.active_time)
                if self.active_time>=self.path.duration:self.change('ARC_SETTLE',t)
            xy_target=(np.zeros(2) if paused or self.phase=='ARC_SETTLE' else feedforward)+c.xy_kp*(ref[:2]-p[:2])
            length=float(np.linalg.norm(xy_target))
            if length>c.max_xy_speed_m_s:xy_target*=c.max_xy_speed_m_s/length
            self.velocity=slew_velocity(self.velocity,xy_target,z_target,dt,b.decel_m_s2,c.vertical_accel_m_s2)
            xy_error=float(np.linalg.norm(ref[:2]-p[:2]));yaw_error=wrap(ref_yaw-yaw)
            debug.update(arc_progress_deg=angle,arc_ref_elapsed_s=self.active_time,arc_paused=int(paused),
                         reference_n=ref[0],reference_e=ref[1],reference_d=ref[2],
                         xy_tracking_error_m=xy_error,yaw_error_deg=yaw_error,
                         reference_speed_m_s=float(np.linalg.norm(feedforward)))
            if self.phase=='ARC_SETTLE':
                # The reference has ended; small position/height correction
                # velocities must not block a measured, stable position handoff.
                ready=(np.linalg.norm(v)<=b.stop_speed_m_s
                       and xy_error<=.5 and abs(height_error)<=c.height_tolerance_m
                       and abs(yaw_error)<=c.yaw_tolerance_deg)
                if self.stable(t,ready,b.stop_confirm_s):
                    self.anchor=ref.copy();self.yaw=ref_yaw;self.change('FINAL_HOLD',t)
                    return self.command('position',self.anchor,self.yaw,debug)
            return self.command('velocity',self.velocity,ref_yaw,debug)
        raise RecoveryFault('INVALID_RECOVERY_PHASE')

    def command(self,kind,target,yaw,debug):
        return dict(phase=self.phase,kind=kind,target=np.asarray(target).copy(),yaw=float(yaw),debug=debug)


@dataclass(frozen=True)
class SearchConfig:
    history_s: float=.8
    min_history_s: float=.3
    min_samples: int=5
    max_bbox_gap_s: float=.2
    freeze_max_age_s: float=1.5
    max_cue_age_s: float=30.
    prediction_horizon_s: float=1.
    max_los_rate_deg_s: float=15.
    max_fit_rmse_deg: float=3.
    base_half_width_deg: float=20.
    age_width_deg_s: float=2.
    translation_width_deg_m: float=2.
    broad_search_translation_m: float=20.
    yaw_rate_deg_s: float=15.
    yaw_accel_deg_s2: float=15.
    yaw_pause_deg: float=20.
    search_timeout_s: float=60.
    edge_dwell_s: float=.3
    camera_stale_s: float=.5
    reacquire_s: float=.5
    reacquire_fresh_s: float=.2
    max_ray_rate_deg_s: float=30.
    ray_jump_margin_deg: float=3.
    position_drift_m: float=2.
    drift_confirm_s: float=1.

    def __post_init__(self):
        if any(not math.isfinite(v) or v<=0 for v in asdict(self).values()):raise ValueError('Search parameters must be positive/finite')
        if not 2<=self.min_samples<=30 or self.min_history_s>self.history_s:raise ValueError('Invalid bearing history')
        if not 5<=self.yaw_rate_deg_s<=20 or not 10<=self.search_timeout_s<=90:raise ValueError('Trial search bounds exceeded')
        if self.base_half_width_deg>90:raise ValueError('Initial search sector too wide')


class BearingMemory:
    def __init__(self,camera,sample_rotation,sample_position,config,log=None):
        self.camera=camera;self.sample_rotation=sample_rotation;self.sample_position=sample_position
        self.c=config;self.log=log;self.samples=deque(maxlen=512);self.candidate=deque(maxlen=256)
        self.last_frame_t=None;self.frozen=None;self.freeze_reason='NOT_FROZEN'

    def observe(self,t,box):
        row=dict(t_s=t,status='NO_BBOX',x1='',y1='',x2='',y2='',azimuth_deg='',elevation_deg='',attitude_bracket_s='')
        accepted=None
        if self.last_frame_t is not None and t<=self.last_frame_t:
            row['status']='LATE_BBOX_DROPPED';self.candidate.clear()
            if self.log is not None:self.log.write(**row)
            return
        self.last_frame_t=t
        if box is not None:
            row.update(dict(zip(('x1','y1','x2','y2'),box)))
            try:
                if (len(box)!=4 or not all(math.isfinite(v) for v in box)
                    or not 0<=box[0]<box[2]<=self.camera.width or not 0<=box[1]<box[3]<=self.camera.height):
                    raise ValueError('INVALID_BBOX')
                if min(box[0],box[1],self.camera.width-box[2],self.camera.height-box[3])<=2:raise ValueError('CLIPPED_BBOX')
                if min(box[2]-box[0],box[3]-box[1])<2:raise ValueError('BBOX_TOO_SMALL')
                rotation,gap=self.sample_rotation(t)
                ray=rotation.apply(self.camera.ray(((box[0]+box[2])/2,(box[1]+box[3])/2)))
                ray=ray/np.linalg.norm(ray)
                if not np.all(np.isfinite(ray)) or np.linalg.norm(ray[:2])<.1:raise ValueError('AZIMUTH_UNOBSERVABLE')
                az=math.degrees(math.atan2(ray[1],ray[0]));el=math.degrees(math.atan2(-ray[2],np.linalg.norm(ray[:2])))
                row.update(status='OK',azimuth_deg=az,elevation_deg=el,attitude_bracket_s=gap)
                accepted=dict(t=t,ray=ray,az=az,el=el)
            except (ValueError,TypeError,IndexError) as exc:row['status']=str(exc)
        if accepted is None:
            # One delayed attitude bracket is not evidence that the image target vanished.
            sync_missing=row['status'] in ('NO_ATTITUDE_BRACKET','ATTITUDE_BRACKET_TOO_WIDE')
            if not sync_missing or (self.candidate and t-self.candidate[-1]['t']>self.c.max_bbox_gap_s):self.candidate.clear()
        else:
            if self.candidate:
                old=self.candidate[-1];dt=t-old['t']
                angle=math.degrees(math.acos(float(np.clip(np.dot(old['ray'],accepted['ray']),-1,1))))
                if dt<=0 or dt>self.c.max_bbox_gap_s or angle>self.c.ray_jump_margin_deg+self.c.max_ray_rate_deg_s*dt:
                    self.candidate.clear()
            self.samples.append(accepted);self.candidate.append(accepted)
        if self.log is not None:self.log.write(**row)

    def invalidate(self,reason):
        self.samples.clear();self.candidate.clear();self.frozen=None;self.freeze_reason=reason

    def freeze(self,t):
        self.frozen=None
        samples=[s for s in self.samples if s['t']<=t]
        if not samples or t-samples[-1]['t']>self.c.freeze_max_age_s:
            self.freeze_reason='NO_RECENT_USABLE_BEARING';return
        end=samples[-1]['t'];recent=[s for s in samples if s['t']>=end-self.c.history_s]
        for i in range(len(recent)-1,0,-1):
            if recent[i]['t']-recent[i-1]['t']>self.c.max_bbox_gap_s:
                recent=recent[i:];break
        if len(recent)<self.c.min_samples or recent[-1]['t']-recent[0]['t']<self.c.min_history_s:
            self.freeze_reason='INSUFFICIENT_BEARING_HISTORY';return
        times=np.array([s['t']-end for s in recent]);angles=np.degrees(np.unwrap(np.radians([s['az'] for s in recent])))
        slope,offset=np.polyfit(times,angles,1);rmse=float(np.sqrt(np.mean((angles-(offset+slope*times))**2)))
        applied=float(np.clip(slope,-self.c.max_los_rate_deg_s,self.c.max_los_rate_deg_s)) if rmse<=self.c.max_fit_rmse_deg else 0.
        position=np.asarray(self.sample_position(),dtype=float)
        if position.shape!=(3,) or not np.all(np.isfinite(position)):
            self.freeze_reason='INVALID_OWN_FREEZE_POSITION';return
        self.frozen=dict(last_t=end,azimuth_deg=recent[-1]['az'],elevation_deg=recent[-1]['el'],
                         los_rate_deg_s=applied,raw_los_rate_deg_s=float(slope),fit_rmse_deg=rmse,
                         samples=len(recent),own_position_at_takeover=position.tolist())
        self.freeze_reason='FROZEN'

    def plan(self,t,position,yaw):
        if self.frozen is None:return None,self.freeze_reason
        cue=self.frozen;age=t-cue['last_t']
        if not 0<=age<=self.c.max_cue_age_s:return None,'CUE_EXPIRED'
        displacement=float(np.linalg.norm(np.asarray(position)-cue['own_position_at_takeover']))
        center=wrap(cue['azimuth_deg']+cue['los_rate_deg_s']*min(age,self.c.prediction_horizon_s))
        width=min(180.,self.c.base_half_width_deg+self.c.age_width_deg_s*age+self.c.translation_width_deg_m*displacement)
        broad=displacement>=self.c.broad_search_translation_m
        if broad:width=180. # Range unknown: target may now be behind after own translation.
        direction=(1 if cue['los_rate_deg_s']>0 else -1) if abs(cue['los_rate_deg_s'])>=1 else (1 if wrap(center-yaw)>=0 else -1)
        return dict(center_deg=center,half_width_deg=width,initial_direction=direction,cue_age_s=age,
                    translation_m=displacement,los_rate_deg_s=cue['los_rate_deg_s'],
                    reason='BROAD_SECTOR_AFTER_TRANSLATION' if broad else 'LAST_SEEN_LOS_SECTOR',
                    elevation_deg=cue['elevation_deg'],cue=dict(cue)),None

    def reacquired(self,t,search_start):
        rows=[s for s in self.candidate if search_start<=s['t']<=t]
        if not rows:return False,0,0.
        span=rows[-1]['t']-rows[0]['t']
        good=(len(rows)>=self.c.min_samples and span>=self.c.reacquire_s
              and t-rows[-1]['t']<=self.c.reacquire_fresh_s)
        return good,len(rows),span


class YawSweep:
    def __init__(self,start_yaw,plan,config):
        self.c=config;center=start_yaw+wrap(plan['center_deg']-start_yaw)
        side=plan['initial_direction'];w=plan['half_width_deg']
        self.waypoints=[center,center+side*w,center-side*w]
        self.start=float(start_yaw);self.segment=0;self.active=0.;self.dwell_since=None;self.done=False
        self.last_ref=float(start_yaw)

    def profile(self):
        delta=self.waypoints[self.segment]-self.start;distance=abs(delta);sign=1 if delta>=0 else -1
        speed=min(self.c.yaw_rate_deg_s,math.sqrt(distance*self.c.yaw_accel_deg_s2))
        if speed<1e-9:return self.start,0.,0.
        ta=speed/self.c.yaw_accel_deg_s2;da=.5*self.c.yaw_accel_deg_s2*ta*ta
        cruise=max(0.,(distance-2*da)/speed);duration=2*ta+cruise;t=min(self.active,duration)
        if t<ta:d=.5*self.c.yaw_accel_deg_s2*t*t;v=self.c.yaw_accel_deg_s2*t
        elif t<ta+cruise:d=da+speed*(t-ta);v=speed
        else:remaining=duration-t;d=distance-.5*self.c.yaw_accel_deg_s2*remaining**2;v=self.c.yaw_accel_deg_s2*remaining
        return self.start+sign*d,sign*v,duration

    def step(self,t,dt,actual_yaw):
        if self.done:return wrap(self.last_ref),0.,False
        paused=abs(wrap(self.last_ref-actual_yaw))>self.c.yaw_pause_deg
        if not paused:self.active+=dt
        ref,rate,duration=self.profile();self.last_ref=ref
        if self.active>=duration and abs(wrap(ref-actual_yaw))<=8:
            if self.dwell_since is None:self.dwell_since=t
            if t-self.dwell_since>=self.c.edge_dwell_s:
                self.start=self.waypoints[self.segment];self.segment+=1;self.active=0.;self.dwell_since=None
                if self.segment==len(self.waypoints):self.done=True
        else:self.dwell_since=None
        return wrap(ref),rate,paused


class SearchController:
    def __init__(self,brake,altitude,search,memory,t,v,p,yaw):
        self.b=brake;self.a=altitude;self.c=search;self.memory=memory
        self.braking=AltitudeArcController(brake,altitude,t,v,p,yaw,enable_arc=False)
        self.previous=t;self.phase='ALT_BRAKING';self.stable_since=None;self.pre_start=None
        self.anchor=None;self.hold_yaw=yaw;self.search_start=None;self.sweep=None;self.search_plan=None
        self.reason='WAIT_MEASURED_STOP';self.bad_drift_since=None

    def step(self,t,v,p,yaw):
        dt=min(max(t-self.previous,0.),self.b.max_step_s);self.previous=t
        # Reuse the existing altitude/own-state guards in all phases.
        cmd=self.braking.step(t,v,p,yaw)
        debug=dict(search_reason=self.reason,cue_age_s='',search_center_deg='',search_half_width_deg='',
                   search_los_rate_deg_s='',search_translation_m='',search_elapsed_s='',search_segment='',
                   search_yaw_rate_deg_s=0.,search_paused=0,reacquire_samples=0,reacquire_span_s=0.)
        if self.phase=='ALT_BRAKING':
            if cmd['phase']=='HOLD_POSITION':
                self.phase='PRE_SEARCH_HOLD';self.pre_start=t;self.anchor=cmd['target'].copy();self.hold_yaw=cmd['yaw']
            else:
                debug['search_reason']=('WAIT_VERTICAL_STOP' if cmd['phase']=='VERTICAL_BRAKING'
                                        else 'WAIT_MEASURED_STOP')
                cmd['debug'].update(debug);return cmd
        error=float(np.linalg.norm(np.asarray(p)-self.anchor))
        if error>self.c.position_drift_m:
            if self.bad_drift_since is None:self.bad_drift_since=t
            if t-self.bad_drift_since>=self.c.drift_confirm_s:raise RecoveryFault('SEARCH_POSITION_DRIFT')
        else:self.bad_drift_since=None
        if self.phase=='PRE_SEARCH_HOLD':
            ready=(error<=.5 and np.linalg.norm(v)<=self.b.stop_speed_m_s
                   and abs(p[2]-self.braking.down_target)<=self.a.height_tolerance_m
                   and abs(wrap(self.hold_yaw-yaw))<=self.a.yaw_tolerance_deg)
            if not ready:self.stable_since=None
            elif self.stable_since is None:self.stable_since=t
            if ready and t-self.stable_since>=self.a.pre_hold_s:
                plan,reason=self.memory.plan(t,p,yaw)
                if plan is None:self.phase='SEARCH_UNAVAILABLE_HOLD';self.reason=reason
                else:
                    self.search_plan=plan;self.search_start=t;self.sweep=YawSweep(self.hold_yaw,plan,self.c)
                    self.phase='SEARCH_YAW';self.reason=plan['reason']
            elif t-self.pre_start>self.a.pre_hold_timeout_s:raise RecoveryFault('PRE_SEARCH_HOLD_TIMEOUT')
        if self.phase=='SEARCH_YAW':
            good,count,span=self.memory.reacquired(t,self.search_start)
            if good:self.phase='TARGET_FOUND_HOLD';self.reason='FRESH_STABLE_BBOX_AFTER_SEARCH_START'
            elif self.memory.last_frame_t is None or t-self.memory.last_frame_t>self.c.camera_stale_s:
                self.phase='CAMERA_STALE_HOLD';self.reason='CAMERA_STREAM_STALE'
            elif t-self.search_start>=self.c.search_timeout_s:
                self.phase='SEARCH_TIMEOUT_HOLD';self.reason='SEARCH_TIME_LIMIT'
            else:
                self.hold_yaw,rate,paused=self.sweep.step(t,dt,yaw)
                debug['search_yaw_rate_deg_s']=rate;debug['search_paused']=int(paused)
                if self.sweep.done:
                    width=self.search_plan['half_width_deg']
                    if width<180.:
                        self.search_plan=dict(self.search_plan,half_width_deg=min(180.,max(width*1.5,width+30.)),reason='EXPANDED_SECTOR')
                        self.sweep=YawSweep(self.hold_yaw,self.search_plan,self.c);self.reason='EXPANDED_SECTOR'
                    else:self.phase='SEARCH_EXHAUSTED_HOLD';self.reason='SECTOR_SWEEP_COMPLETE_NO_TARGET'
            debug.update(reacquire_samples=count,reacquire_span_s=span)
        if self.search_plan is not None:
            plan=self.search_plan
            debug.update(cue_age_s=t-plan['cue']['last_t'],search_center_deg=plan['center_deg'],
                search_half_width_deg=plan['half_width_deg'],search_los_rate_deg_s=plan['los_rate_deg_s'],
                search_translation_m=plan['translation_m'],search_elapsed_s=t-self.search_start,
                search_segment=self.sweep.segment)
        cmd.update(phase=self.phase,kind='position',target=self.anchor.copy(),yaw=self.hold_yaw)
        cmd['debug'].update(debug,search_reason=self.reason,yaw_error_deg=wrap(self.hold_yaw-yaw))
        return cmd


class CurveBearingMemory(BearingMemory):
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        self.weak=deque(maxlen=256)
        self.exit_samples=deque(maxlen=512)

    def observe(self,t,box):
        previous_frame=self.last_frame_t
        super().observe(t,box)
        if previous_frame is not None and t<=previous_frame:
            self.weak.clear();return
        try:
            if (box is None or len(box)!=4 or not all(math.isfinite(x) for x in box)
                    or not 0<=box[0]<box[2]<=self.camera.width
                    or not 0<=box[1]<box[3]<=self.camera.height
                    or min(box[2]-box[0],box[3]-box[1])<1):
                self.weak.clear();return
            rotation,_=self.sample_rotation(t)
            u=(box[0]+box[2])/2;v=(box[1]+box[3])/2
            ray=rotation.apply(self.camera.ray((u,v)));ray/=np.linalg.norm(ray)
            if not np.all(np.isfinite(ray)) or np.linalg.norm(ray[:2])<.1:
                self.weak.clear();return
            az=math.degrees(math.atan2(ray[1],ray[0]))
            item=dict(t=t,ray=ray,az=az,u=u,v=v,
                ex=(u-self.camera.cx)/(self.camera.width/2),
                ey=(v-self.camera.cy)/(self.camera.height/2),
                strong=(min(box[2]-box[0],box[3]-box[1])>=2
                    and min(box[0],box[1],self.camera.width-box[2],self.camera.height-box[3])>2))
            if self.weak:
                old=self.weak[-1];dt=t-old['t']
                angle=math.degrees(math.acos(float(np.clip(np.dot(old['ray'],ray),-1,1))))
                if dt>self.c.max_bbox_gap_s or angle>self.c.ray_jump_margin_deg+self.c.max_ray_rate_deg_s*dt:
                    self.weak.clear()
            self.weak.append(item)
            self.exit_samples.append(item)
        except (ValueError,TypeError,IndexError):
            # A short missing bracket may be filled by the next frame. Never
            # invent attitude or extend freshness from an unsynchronized image.
            if self.weak and t-self.weak[-1]['t']>self.c.max_bbox_gap_s:self.weak.clear()

    def capture_target(self,t,start):
        if not self.weak:return None
        item=self.weak[-1]
        return item if start<=item['t']<=t and t-item['t']<=self.c.reacquire_fresh_s else None

    def invalidate(self,reason):
        super().invalidate(reason);self.weak.clear();self.exit_samples.clear()

    def freeze(self,t):
        # Weak boxes are admissible direction cues, never guidance confirmation.
        # Keep base history fitting and own-position validation in one place.
        saved=self.samples
        history=[s for s in self.exit_samples if s['t']<=t]
        if history:
            self.samples=deque((dict(s,el=math.degrees(math.atan2(-s['ray'][2],np.linalg.norm(s['ray'][:2]))))
                                for s in history),maxlen=512)
        try:super().freeze(t)
        finally:self.samples=saved
        if self.frozen is not None and history:
            last=history[-1]
            recent=history[-self.frozen['samples']:]
            times=np.array([s['t']-last['t'] for s in recent])
            # Image-side first; image drift breaks a near-center tie. NED LOS
            # remains attitude compensated for the actual camera heading target.
            drift=float(np.polyfit(times,[s['ex'] for s in recent],1)[0]) if len(recent)>1 else 0.
            side=last['ex'] if abs(last['ex'])>=.15 else drift
            self.frozen.update(image_exit_ex=last['ex'],image_exit_rate_s=drift,
                image_direction=(1 if side>0 else -1) if abs(side)>.02 else None)

    def plan(self,t,position,yaw):
        plan,reason=super().plan(t,position,yaw)
        if plan is not None and self.frozen.get('image_direction') is not None:
            plan['initial_direction']=self.frozen['image_direction']
            plan['reason']='LAST_IMAGE_SIDE_THEN_DRIFT'
        return plan,reason


@dataclass(frozen=True)
class CurveConfig:
    speed_m_s: float=3.
    decel_m_s2: float=.8
    lateral_accel_m_s2: float=1.
    min_radius_m: float=12.
    max_yaw_rate_deg_s: float=15.
    max_sweep_deg: float=270.
    max_curve_s: float=75.
    max_vertical_excursion_m: float=30.
    velocity_error_m_s: float=5.
    yaw_error_deg: float=45.
    tracking_fault_s: float=1.
    camera_stale_s: float=1.
    cue_max_age_s: float=1.5
    capture_speed_m_s: float=3.
    capture_yaw_kp: float=1.5
    capture_vertical_gain_m_s: float=1.
    capture_center_x: float=.45
    capture_center_y: float=.55
    capture_confirm_s: float=.3
    handoff_max_speed_m_s: float=4.

    def __post_init__(self):
        if any(not math.isfinite(v) or v<=0 for v in asdict(self).values()):
            raise ValueError('Curve parameters must be finite and positive')
        if not 1<=self.speed_m_s<=4 or not 8<=self.min_radius_m<=25:
            raise ValueError('Curve trial speed/radius bounds exceeded')
        if not 90<=self.max_sweep_deg<=360 or not 5<=self.max_yaw_rate_deg_s<=20:
            raise ValueError('Invalid curve sweep/yaw bounds')
        if not 0<self.capture_center_x<1 or not 0<self.capture_center_y<1:
            raise ValueError('Capture center must lie inside image')
        if not 1<=self.capture_speed_m_s<=self.handoff_max_speed_m_s<=4:
            raise ValueError('Invalid moving handoff speed bounds')


class CurveController:
    def __init__(self,brake,altitude,config,memory,t,velocity,position,yaw):
        altitude.validate(brake)
        self.b=brake;self.a=altitude;self.c=config;self.memory=memory
        self.start=self.previous=t;self.velocity=np.asarray(velocity,dtype=float).copy()
        self.origin=np.asarray(position,dtype=float).copy();self.reference=self.origin.copy()
        if (self.velocity.shape!=(3,) or self.origin.shape!=(3,)
                or not np.all(np.isfinite(np.r_[self.velocity,self.origin,yaw,t]))):
            raise RecoveryFault('INVALID_CURVE_SEED')
        self.yaw=float(yaw);self.height=float(self.origin[2])
        self.initial_vertical=float(self.velocity[2]);self.vertical_stopping=True
        self.stop_duration=abs(self.initial_vertical)/altitude.vertical_accel_m_s2
        stop=self.initial_vertical*abs(self.initial_vertical)/(2*altitude.vertical_accel_m_s2)
        self.lower=min(0.,stop)-altitude.max_height_error_m
        self.upper=max(0.,stop)+altitude.max_height_error_m
        if max(abs(self.lower),abs(self.upper))>config.max_vertical_excursion_m:
            raise RecoveryFault('CURVE_VERTICAL_ENVELOPE_LIMIT')
        self.stop_displacement=stop;self.extended_height=True
        plan,reason=memory.plan(t,self.origin,yaw)
        if plan is None or not 0<=plan['cue_age_s']<=config.cue_max_age_s:
            raise RecoveryFault('CURVE_NO_RECENT_CUE: '+str(reason))
        self.plan=plan;self.direction=plan['initial_direction']
        self.phase='CURVE_DECEL';self.reason='LAST_SEEN_LOS_SIDE'
        self.progress=0.;self.anchor=None;self.terminal=None
        self.stable_since=None;self.vertical_stable=None;self.bad_since=None
        self.speed=float(np.linalg.norm(self.velocity[:2]))
        self.course=math.degrees(math.atan2(self.velocity[1],self.velocity[0])) if self.speed>.1 else yaw
        self.initial_course=self.course
        self.capture_since=None;self.center_since=None

    def stop(self,t,reason):
        self.phase='CURVE_SETTLE';self.terminal=reason;self.settle_start=t
        self.stable_since=None

    def step(self,t,velocity,position,yaw):
        b,a,c=self.b,self.a,self.c
        v=np.asarray(velocity,dtype=float);p=np.asarray(position,dtype=float)
        if v.shape!=(3,) or p.shape!=(3,) or not np.all(np.isfinite(np.r_[v,p,yaw,t])):
            raise RecoveryFault('INVALID_CURVE_OWN_STATE')
        if t<self.previous:raise RecoveryFault('NONMONOTONIC_CONTROL_TIME')
        dt=min(t-self.previous,b.max_step_s);self.previous=t
        error=float(p[2]-self.height)
        if not self.vertical_stopping and abs(error)<=a.max_height_error_m:self.extended_height=False
        lower=self.lower if self.extended_height else -a.max_height_error_m
        upper=self.upper if self.extended_height else a.max_height_error_m
        if not lower<=error<=upper:raise RecoveryFault('CURVE_ALTITUDE_ERROR_LIMIT')
        if self.vertical_stopping:
            z_target=0.
            ready=abs(self.velocity[2])<=.05 and abs(v[2])<=a.vertical_stop_speed_m_s
            if not ready:self.vertical_stable=None
            elif self.vertical_stable is None:self.vertical_stable=t
            if ready and t-self.vertical_stable>=a.vertical_stop_confirm_s:
                self.vertical_stopping=False
            elif t-self.start>self.stop_duration+a.vertical_stop_timeout_margin_s:
                raise RecoveryFault('CURVE_VERTICAL_STOP_TIMEOUT')
        else:z_target=float(np.clip(-a.altitude_kp*error,-a.vertical_speed_m_s,a.vertical_speed_m_s))
        active=self.phase in ('CURVE_DECEL','TARGET_CAPTURE','GUIDANCE_READY')
        candidate=self.memory.capture_target(t,self.start) if active else None
        if active:
            if self.memory.last_frame_t is None or t-self.memory.last_frame_t>c.camera_stale_s:
                self.stop(t,'CAMERA_STALE')
            elif self.progress>=c.max_sweep_deg:self.stop(t,'SWEEP_LIMIT')
            elif t-self.start>=c.max_curve_s:self.stop(t,'TIME_LIMIT')
            elif candidate is not None:
                if self.capture_since is None:self.capture_since=candidate['t']
                self.phase='TARGET_CAPTURE';self.reason='KEEP_CANDIDATE_IN_IMAGE'
            else:
                self.phase='CURVE_DECEL';self.reason='CANDIDATE_LOST_RESUME_CURVE'
                self.capture_since=self.center_since=None
        good,count,span=self.memory.reacquired(t,self.capture_since if self.capture_since is not None else self.start)
        lateral=0.;radius=''
        center_span=0.
        if self.phase in ('CURVE_DECEL','TARGET_CAPTURE'):
            capturing=self.phase=='TARGET_CAPTURE'
            if capturing and not self.vertical_stopping:
                # Fixed camera: bounded vertical translation helps retain the
                # image while altitude feedback and the original envelope stay active.
                z_target=float(np.clip(z_target+c.capture_vertical_gain_m_s*candidate['ey'],
                                       -a.vertical_speed_m_s,a.vertical_speed_m_s))
            # Share one 3D slew budget: vertical first; divide the remaining XY
            # acceleration between tangential slowdown and curvature.
            dz=float(np.clip(z_target-self.velocity[2],-a.vertical_accel_m_s2*dt,a.vertical_accel_m_s2*dt))
            z_accel=abs(dz)/dt if dt>0 else 0.
            xy_budget=math.sqrt(max(0.,b.decel_m_s2**2-z_accel**2))
            lateral=min(c.lateral_accel_m_s2,.7*xy_budget,
                        self.speed**2/c.min_radius_m,
                        self.speed*math.radians(c.max_yaw_rate_deg_s))
            tangential=min(c.decel_m_s2,math.sqrt(max(0.,xy_budget**2-lateral**2)))
            target_speed=max(min(c.capture_speed_m_s if capturing else c.speed_m_s,self.speed),self.speed-tangential*dt)
            turn_rate=math.degrees(lateral/max(self.speed,.1))
            desired_turn=(wrap(candidate['az']-self.course) if capturing else self.direction*180.)
            dtheta=float(np.clip(desired_turn,-turn_rate*dt,turn_rate*dt))
            dtheta=float(np.clip(dtheta,-(c.max_sweep_deg-self.progress),c.max_sweep_deg-self.progress))
            old_course=self.course
            self.course+=dtheta
            xy=target_speed*np.array([math.cos(math.radians(self.course)),math.sin(math.radians(self.course))])
            radius=self.speed**2/lateral if lateral>1e-9 else ''
            self.velocity=slew_velocity(self.velocity,xy,z_target,dt,b.decel_m_s2,a.vertical_accel_m_s2)
            # Derive progress from the ACTUAL bounded velocity setpoint, not a
            # faster analytic heading that the slew limiter might fail to follow.
            new_speed=float(np.linalg.norm(self.velocity[:2]))
            new_course=math.degrees(math.atan2(self.velocity[1],self.velocity[0])) if new_speed>.1 else self.course
            self.progress+=abs(wrap(new_course-old_course))
            self.course=new_course;self.speed=new_speed
            if capturing:
                centered=(candidate['strong'] and abs(candidate['ex'])<=c.capture_center_x
                          and abs(candidate['ey'])<=c.capture_center_y and good)
                if not centered:self.center_since=None
                elif self.center_since is None:self.center_since=t
                center_span=0. if self.center_since is None else t-self.center_since
                if (centered and center_span>=c.capture_confirm_s and not self.vertical_stopping
                        and np.linalg.norm(v[:2])<=c.handoff_max_speed_m_s
                        and self.speed<=c.handoff_max_speed_m_s and abs(v[2])<=a.vertical_speed_m_s
                        and abs(wrap(candidate['az']-yaw))<=a.yaw_tolerance_deg):
                    self.phase='GUIDANCE_READY'
        elif self.phase=='CURVE_SETTLE':
            self.velocity=slew_velocity(self.velocity,[0,0],z_target,dt,b.decel_m_s2,a.vertical_accel_m_s2)
            ready=(not self.vertical_stopping and np.linalg.norm(self.velocity[:2])<=.05
                   and np.linalg.norm(v)<=b.stop_speed_m_s and abs(error)<=a.height_tolerance_m
                   and abs(wrap(self.yaw-yaw))<=a.yaw_tolerance_deg)
            if not ready:self.stable_since=None
            elif self.stable_since is None:self.stable_since=t
            if ready and t-self.stable_since>=b.stop_confirm_s:
                self.anchor=np.array([p[0],p[1],self.height]);self.phase=self.terminal+'_HOLD'
            elif t-self.settle_start>b.max_brake_s:raise RecoveryFault('CURVE_SETTLE_TIMEOUT')
        # During capture point the camera at observed LOS instead of sweeping
        # past it. Yaw and velocity course may differ while the arc straightens.
        if self.phase in ('CURVE_DECEL','TARGET_CAPTURE','GUIDANCE_READY'):
            yaw_target=candidate['az'] if self.phase!='CURVE_DECEL' else self.course
            yaw_step=wrap(yaw_target-self.yaw)*(min(1.,c.capture_yaw_kp*dt) if candidate is not None else 1.)
            self.yaw=wrap(self.yaw+float(np.clip(yaw_step,-c.max_yaw_rate_deg_s*dt,c.max_yaw_rate_deg_s*dt)))
        tracking_bad=(np.linalg.norm(v-self.velocity)>c.velocity_error_m_s or abs(wrap(self.yaw-yaw))>c.yaw_error_deg)
        if tracking_bad:
            if self.bad_since is None:self.bad_since=t
            if t-self.bad_since>=c.tracking_fault_s:raise RecoveryFault('CURVE_TRACKING_LIMIT')
        else:self.bad_since=None
        self.reference+=self.velocity*dt
        debug=dict(height_target_d=self.height,height_error_m=error,reference_n=self.reference[0],
            reference_e=self.reference[1],reference_d=self.height,yaw_error_deg=wrap(self.yaw-yaw),
            vertical_stop_displacement_m=self.stop_displacement,height_error_lower_m=lower,
            height_error_upper_m=upper,stopping_envelope_active=int(self.extended_height),
            curve_direction='right' if self.direction>0 else 'left',curve_progress_deg=self.progress,
            curve_radius_m=radius,curve_horizontal_speed_m_s=float(np.linalg.norm(self.velocity[:2])),
            curve_lateral_accel_m_s2=lateral,curve_terminal_reason=self.terminal or '',
            curve_actual_course_deg=math.degrees(math.atan2(v[1],v[0])),
            capture_ex=candidate['ex'] if candidate else '',capture_ey=candidate['ey'] if candidate else '',
            capture_strong=int(candidate['strong']) if candidate else 0,capture_center_span_s=center_span,
            reacquire_samples=count,reacquire_span_s=span,search_reason=self.terminal or self.reason,
            search_center_deg=self.plan['center_deg'],search_los_rate_deg_s=self.plan['los_rate_deg_s'])
        return dict(phase=self.phase,kind='position' if self.anchor is not None else 'velocity',
                    target=self.anchor.copy() if self.anchor is not None else self.velocity.copy(),yaw=self.yaw,debug=debug)


def outcome_status(monitor):
    """Display labels for the existing simulation criterion, not external truth."""
    if monitor.contact_seen:
        return "SUCCESS"
    if monitor.last_state=="SUSPECTED_MISS":
        return "MISS"
    return "UNKNOWN"
