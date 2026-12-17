"""Browser viewer for selected walking + frozen recovery, with optional saved-pose replay."""
import argparse,json,math
from pathlib import Path
from datetime import datetime
from dataclasses import asdict
import torch
import viser
from mjlab.envs import ManagerBasedRlEnv
from mjlab.envs.mdp.events import push_by_setting_velocity
from mjlab.rl import RslRlVecEnvWrapper
from mjlab.tasks.registry import load_rl_cfg
from mjlab.utils.torch import configure_torch_backends
from mjlab.viewer import ViserPlayViewer
from evaluate_recovery_robustness import VectorPolicy,make_cfg,load_actor,TASK,ROOT
from recovery_switch import SwitchConfig,RecoverySwitch
from recovery_switch_candidate import PersistentTiltSwitch
from recovery_switch_low_pose import LowPoseSwitch,LowPoseConfig
from recovery_snapshot import restore,sha256,physics_health
SOURCE=ROOT/'logs/train_20261106_023905/test'

class SelectedViewer(ViserPlayViewer):
    def __init__(self,*args,record=None,**kwargs):
        super().__init__(*args,**kwargs);self.record=record
    def setup(self):
        self.pause();super().setup()
        self._command_callbacks=[]
        with self._server.gui.add_folder('Walk / recovery test'):
            self.mode_text=self._server.gui.add_text('Policy',initial_value='WALK',disabled=True)
            self.pose_text=self._server.gui.add_text('Body height / tilt',initial_value='',disabled=True)
            self.cmd_text=self._server.gui.add_text('Command vx / yaw',initial_value='',disabled=True)
            self._server.gui.add_markdown('Use the buttons below. Commands / Twist inputs are overridden. Starts paused.')
            for label,command in [('Forward',[.2,0,0]),('Forward + left',[.2,0,.6]),('Forward + right',[.2,0,-.6]),('Turn left',[0,0,.6]),('Turn right',[0,0,-.6]),('Stop / stand',[0,0,0])]:
                button=self._server.gui.add_button(label)
                def click(event,c=command):self.request_action('walk_command',{'type':'walk_command','command':c})
                button.on_click(click)
                self._command_callbacks.append((command,click))
            strength=self._server.gui.add_slider('Push delta-v (m/s)',min=0.,max=1.6,step=.1,initial_value=1.)
            direction=self._server.gui.add_slider('Push direction (body deg)',min=0,max=315,step=45,initial_value=0)
            push=self._server.gui.add_button('Push once')
            @push.on_click
            def push_clicked(_event):self.request_action('push_once',{'type':'push_once','strength':float(strength.value),'direction':float(direction.value)})
            self._push_callback=push_clicked
            self._push_strength=strength;self._push_direction=direction
            replay=self._server.gui.add_button('Replay saved pose',disabled=self.record is None)
            @replay.on_click
            def replay_clicked(_event):self.request_action('replay_pose',{'type':'replay_pose'})
            self._replay_callback=replay_clicked
    def _handle_custom_action(self,action,payload):
        raw=self.env.unwrapped
        # request_action maps unrecognized names to ViewerAction.CUSTOM.
        # Dispatch from the payload, which survives that queue conversion.
        kind=payload.get('type') if isinstance(payload,dict) else None
        if kind=='walk_command':self.policy.set_targets([payload['command']]);return True
        if kind=='push_once':
            angle=float(raw.scene['robot'].data.heading_w[0])+math.radians(payload['direction'])
            dx=payload['strength']*math.cos(angle);dy=payload['strength']*math.sin(angle)
            push_by_setting_velocity(raw,torch.tensor([0],device=raw.device),{'x':(dx,dx),'y':(dy,dy)})
            raw.sim.forward()
            with (self.policy.output/'pushes.jsonl').open('a') as f:f.write(json.dumps({'time_s':self.policy.step*raw.step_dt,**payload})+'\n')
            return True
        if kind=='replay_pose' and self.record is not None:
            self.env.reset();restore(raw,self.policy,self.record['snapshot']);self.policy.set_targets([self.record['metadata']['command']]);return True
        return super()._handle_custom_action(action,payload)
    def _handle_gui_reset(self,all_envs):
        super()._handle_gui_reset(all_envs);self.policy.reset()
    def sync_env_to_viewer(self):
        super().sync_env_to_viewer()
        if hasattr(self,'mode_text'):
            h,t,_=self.policy.state();self.mode_text.value=RecoverySwitch.NAMES[int(self.policy.switch.mode[0])]
            self.pose_text.value=f'{float(h[0]):.3f} m / {float(t[0]):.1f} deg'
            self.cmd_text.value=f'{float(self.policy.targets[0,0]):.2f} m/s / {float(self.policy.targets[0,2]):.2f} rad/s'

def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--port',type=int,default=8084)
 p.add_argument('--switch',choices=('previous','low-pose'),default='low-pose');p.add_argument('--case')
 p.add_argument('--viewer-smoke',action='store_true');a=p.parse_args()
 m=json.loads((SOURCE/'manifest.json').read_text())['baseline']
 for name,digest in m['compatibility_files'].items():assert sha256(ROOT/name)==digest,name
 paths={k:ROOT/v['path'] for k,v in m['checkpoints'].items()}
 for k,path in paths.items():assert sha256(path)==m['checkpoints'][k]['sha256']
 out=ROOT/'logs/selected_walk_viewer'/datetime.now().strftime('%Y%m%d_%H%M%S_%f');out.mkdir(parents=True)
 record=None
 if a.case:
  allowed={r['id']:r for r in json.loads((SOURCE/'index.json').read_text())['trials'] if r['snapshot']}
  if a.case not in allowed:p.error('Case must identify a saved snapshot in the selected-policy test')
  record=torch.load(SOURCE/allowed[a.case]['snapshot'],map_location='cpu',weights_only=True)
 (out/'manifest.json').write_text(json.dumps(dict(checkpoints=m['checkpoints'],switch=a.switch,low_pose=asdict(LowPoseConfig()),case=a.case,training=False,port=a.port),indent=2))
 configure_torch_backends();raw=ManagerBasedRlEnv(cfg=make_cfg(1,42),device='cuda:0')
 env=RslRlVecEnvWrapper(raw,clip_actions=load_rl_cfg(TASK).clip_actions);server=None;viewer=None
 try:
  policy=VectorPolicy(raw,load_actor(env,paths['walk']),load_actor(env,paths['recovery']),.2,out,SwitchConfig())
  policy.switch=(LowPoseSwitch if a.switch=='low-pose' else PersistentTiltSwitch)(1,raw.device,raw.step_dt,SwitchConfig())
  policy.set_targets([[.2,0,0]]);env.reset();policy.reset()
  server=viser.ViserServer(port=a.port,label='MicroDuck selected walk + recovery')
  viewer=SelectedViewer(env,policy,viser_server=server,record=record)
  if record is not None:viewer._handle_custom_action('replay_pose',{'type':'replay_pose'})
  if a.viewer_smoke:
   with torch.no_grad():
    viewer.setup();assert viewer._is_paused
    for command,callback in viewer._command_callbacks:
     callback(None)
     assert viewer._actions
     viewer._process_actions()
     assert torch.allclose(policy.targets,torch.tensor([command],device=raw.device,dtype=torch.float32))
     assert viewer._execute_step();physics_health(raw)
    before=raw.scene['robot'].data.root_link_vel_w[:,:2].clone()
    viewer._push_strength.value=1.;viewer._push_direction.value=90
    viewer._push_callback(None);viewer._process_actions()
    after=raw.scene['robot'].data.root_link_vel_w[:,:2]
    assert torch.allclose(torch.linalg.vector_norm(after-before,dim=1),torch.ones(1,device=raw.device),atol=1e-5)
    assert viewer._execute_step()
    viewer.request_action('gui_reset',{'type':'gui_reset','all_envs':True});viewer._process_actions()
    assert policy.switch.mode.item()==policy.switch.WALK
    if isinstance(policy.switch,LowPoseSwitch):assert policy.switch.low_pose_time.item()==0
    if record is not None:
     viewer._replay_callback(None);viewer._process_actions()
     assert torch.equal(raw.sim.data.qpos.cpu(),record['snapshot']['state']['data']['qpos'])
    viewer.sync_env_to_viewer()
    print('PASS: registered button callbacks -> event queue -> six commands, body-relative kick, reset, saved pose; finite physics',flush=True)
  else:viewer.run()
 finally:
  if a.viewer_smoke and viewer is not None:viewer.close()
  if server is not None:server.stop()
  env.close()
if __name__=='__main__':main()
