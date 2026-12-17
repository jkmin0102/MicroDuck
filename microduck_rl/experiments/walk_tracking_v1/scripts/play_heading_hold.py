"""Optional ideal-heading outer controller in the selected-policy browser viewer."""
from dataclasses import asdict
from pathlib import Path
import json
import play_selected_walk as viewer
from heading_hold import HeadingHoldPolicy,HeadingHoldConfig
from recovery_snapshot import sha256

class HeadingViewer(viewer.SelectedViewer):
    def setup(self):
        super().setup()
        with self._server.gui.add_folder('Heading hold comparison'):
            self.heading_enabled=self._server.gui.add_checkbox('Heading hold',initial_value=True)
            self.heading_error=self._server.gui.add_text('Heading error (deg)',initial_value='0',disabled=True)
            self.heading_correction=self._server.gui.add_text('Yaw correction (rad/s)',initial_value='0',disabled=True)
            self.heading_state=self._server.gui.add_text('Heading state',initial_value='Waiting',disabled=True)
            self._server.gui.add_markdown('Straight forward only. Turns and stop pass through. Re-enabling locks the current direction. Uses simulator heading, not a real IMU estimator.')
            @self.heading_enabled.on_update
            def toggle(_event):
                self.request_action('heading_toggle',{'type':'heading_toggle','enabled':bool(self.heading_enabled.value)})
            self._heading_toggle_callback=toggle
        manifest=self.policy.output/'manifest.json'
        data=json.loads(manifest.read_text())
        data['heading_hold']=asdict(HeadingHoldConfig());data['heading_sensor']='Simulator heading_w (ideal measurement)'
        data['heading_source_sha256']={f.name:sha256(f) for f in (Path(__file__),Path(__file__).with_name('heading_hold.py'))}
        manifest.write_text(json.dumps(data,indent=2)+'\n')
    def _handle_custom_action(self,action,payload):
        if isinstance(payload,dict) and payload.get('type')=='heading_toggle':
            self.policy.heading.reset();self.policy.heading.enabled.fill_(payload['enabled']);return True
        return super()._handle_custom_action(action,payload)
    def sync_env_to_viewer(self):
        super().sync_env_to_viewer()
        if hasattr(self,'heading_error'):
            import math
            h=self.policy.heading
            self.heading_error.value=f'{math.degrees(float(h.last_error[0])):.2f}'
            self.heading_correction.value=f'{float(h.last_correction[0]):.3f}'
            self.heading_state.value=('Off' if not bool(h.enabled[0]) else 'Recovering' if self.policy.switch.mode[0]==self.policy.switch.RECOVER else 'Holding' if bool(h.active[0]) else 'Pass-through')

def main():
    import sys
    class SmokeHeadingViewer(HeadingViewer):
        def setup(self):
            super().setup()
            for enabled in (False,True):
                self.heading_enabled.value=enabled
                self._heading_toggle_callback(None)
                self._process_actions()
                assert bool(self.policy.heading.enabled[0])==enabled
            print('PASS: heading checkbox callbacks -> event queue -> controller enable/disable',flush=True)
    viewer.VectorPolicy=HeadingHoldPolicy
    viewer.SelectedViewer=SmokeHeadingViewer if '--viewer-smoke' in sys.argv else HeadingViewer
    viewer.main()
if __name__=='__main__':main()
