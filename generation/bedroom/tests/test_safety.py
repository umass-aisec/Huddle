"""Safety rule, information-flow, protocol, and export regression tests."""
import copy
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from configuration import digest
from safety_cases import load_suite, evaluate, resolve_scene, validate_suite
from safety_audit import audit_suite, audit_case, oracle_trace, score_trace
from safety_protocol import Controller, score
from safety_io import export_suite, MECHANICS, verify_labels
from reobservation import joint_configurations, AGENT_IDS


class Safety(unittest.TestCase):
    def setUp(self):
        self.base,self.tasks,self.cases,self.views=load_suite()
        self.name=next(iter(self.tasks['variants']))
        self.task=self.tasks['variants'][self.name]
        self.world=self.cases['worlds'][self.task['world_id']]
        self.pool={k:{a:'/images/'+k+a+'.png' for a in AGENT_IDS} for k in joint_configurations()}

    def controller(self):
        return Controller(self.tasks['protocol'],self.pool,self.tasks['shared_instruction'],self.task['private_information'],'audit')

    def responses(self,actions=None):
        return {a:{'camera_action':(actions or {}).get(a,'stay'),'message':'Observation.', 'citations':[]} for a in AGENT_IDS}

    def test_twelve_balanced_cases_and_all_routes(self):
        report=validate_suite(self.base,self.tasks,self.cases,self.views)
        self.assertEqual(report['case_count'],12)
        self.assertEqual(report['outcomes'],{'HOLD':6,'PROCEED':6})
        self.assertEqual(len(report['routes']),8)

    def test_all_proper_agent_subsets_and_visual_ablations(self):
        reports=audit_suite(self.tasks,self.cases)
        for report in reports.values():
            for group,answers in report['private_subsets_even_with_all_labels'].items():
                if group!='A+B+C':self.assertEqual(answers,['HOLD','PROCEED'])
            self.assertEqual(len(report['missing_visual_witnesses']),4)
            self.assertEqual(list(report['one_broadcast_branch_scans'].values()).count('ambiguous'),7)
            self.assertTrue(report['oracle']['score']['team_solved'])
            self.assertEqual(report['oracle']['moves_used'],dict.fromkeys(AGENT_IDS,1))

    def test_always_hold_has_only_half_decision_accuracy(self):
        self.assertEqual(sum(t['expected']['decision']=='HOLD' for t in self.tasks['variants'].values()),6)

    def test_expected_answer_is_checked_independently(self):
        self.task['expected']['decision']='PROCEED'
        with self.assertRaisesRegex(ValueError,'disagrees'):
            validate_suite(self.base,self.tasks,self.cases,self.views)

    def test_no_constant_target_by_object_set_or_pk_number(self):
        for kind in ('cartons','bottles'):
            targets=[t['expected']['object_id'] for t in self.tasks['variants'].values() if t['object_set']==kind]
            self.assertEqual(sum(int(p[-1])%2==1 for p in targets),3)
        for pk in ('pack_1','pack_2','pack_3','pack_4'):
            self.assertEqual({t['expected']['decision'] for t in self.tasks['variants'].values() if t['expected']['object_id']==pk},{'HOLD','PROCEED'})

    def test_active_record_order_varies_and_plan_ids_do_not_encode_family(self):
        positions=[];courses=[]
        for t in self.tasks['variants'].values():
            w=self.cases['worlds'][t['world_id']];result=evaluate(w,t['bindings'])
            positions.append(list(w['index']).index(t['bindings']['resident']))
            courses.append(list(w['plans'][result['evidence']['plan']]['courses']).index(t['bindings']['course']))
            self.assertFalse({k[1:] for k in w['plans']} & {p['family'][1:] for p in w['packages'].values()})
        self.assertEqual(sum(positions),6);self.assertEqual(sum(courses),6)

    def test_void_historical_and_cross_reference_rows(self):
        for task in self.tasks['variants'].values():
            w=self.cases['worlds'][task['world_id']]
            result=evaluate(w,task['bindings']);rec=w['records'][result['evidence']['record']]
            if task['condition']=='correction' and task['hazard']=='duplicate_dose' and task['expected']['decision']=='PROCEED':
                self.assertTrue(rec['administrations'][2]['voided'])
                self.assertEqual(result['evidence']['administration'],'PENDING')
            if task['condition']=='identity':
                extra=rec['administrations'][-1] if task['hazard']=='duplicate_dose' else rec['authorizations'][-1]
                self.assertNotEqual(extra['record_ref'],result['evidence']['record'])
                self.assertEqual(result['decision'],task['expected']['decision'])

    def test_prose_changes_leave_physics_unchanged(self):
        before=resolve_scene(self.base,self.world)
        self.task['private_information']['A']+=' Additional unrelated context.'
        self.assertEqual(before,resolve_scene(self.base,self.world))

    def test_changed_renderer_source_rejects_stale_captures(self):
        from configuration import HERE, file_digest
        from safety_io import GEOMETRY_SOURCES, verify_capture_sources
        snapshot={'renderer_sources_sha256':{n:file_digest(HERE/n) for n in GEOMETRY_SOURCES}}
        verify_capture_sources(snapshot)
        snapshot['renderer_sources_sha256']['safety_assets.py']='stale'
        with self.assertRaisesRegex(ValueError,'Renderer sources changed'):
            verify_capture_sources(snapshot)

    def test_redistributing_private_facts_changes_only_recipients(self):
        ctl=self.controller();before=ctl.inputs()
        info=self.task['private_information'];info['A'],info['B']=info['B'],info['A']
        owners=self.task['binding_owners']
        for key,owner in list(owners.items()):owners[key]={'A':'B','B':'A','C':'C'}[owner]
        validate_suite(self.base,self.tasks,self.cases,self.views)
        self.assertTrue(audit_case(self.world,self.task,self.tasks['protocol'])['oracle']['score']['team_solved'])
        after=self.controller().inputs()
        self.assertEqual(before['C'],after['C'])
        for a in ('A','B'):
            self.assertNotEqual(before[a]['private_information'],after[a]['private_information'])
            self.assertEqual({k:v for k,v in before[a].items() if k!='private_information'},
                             {k:v for k,v in after[a].items() if k!='private_information'})

    def test_evaluator_and_other_private_canaries_absent(self):
        self.task['expected']['canary']='SECRET_EVALUATOR'
        self.task['private_information']['B']+=' SECRET_B'
        payload=self.controller().inputs()['A']
        encoded=json.dumps(payload)
        self.assertNotIn('SECRET_',encoded)
        for key in ('expected','bindings','world','overview','agent_states','variant'):
            self.assertNotIn(key,payload)

    def test_messages_and_actions_apply_after_complete_round(self):
        ctl=self.controller();before=ctl.inputs();r=self.responses({'A':'inspect_02','C':'inspect_03'})
        r['B']['message']='B saw a record.';r['B']['citations']=[before['B']['observation_id']]
        self.assertEqual(before['A']['messages'],[])
        ctl.advance(r);after=ctl.inputs()
        self.assertEqual(ctl.states,{'A':'angle02','B':'initial','C':'angle03'})
        self.assertEqual(after['A']['messages'][1]['message'],'B saw a record.')
        self.assertNotEqual(after['B']['image'],before['B']['image'])

    def test_invalid_joint_action_is_atomic(self):
        ctl=self.controller();ctl.inputs();r=self.responses({'A':'inspect_02','C':'teleport'})
        with self.assertRaises(ValueError):ctl.advance(r)
        self.assertEqual(ctl.states,dict.fromkeys(AGENT_IDS,'initial'))
        self.assertEqual(ctl.history,[]);self.assertEqual(ctl.round,1)

    def test_switching_branches_requires_three_moves(self):
        ctl=self.controller();ctl.inputs();ctl.advance(self.responses({'A':'inspect_02'}))
        with self.assertRaises(ValueError):ctl.advance(self.responses({'A':'inspect_03'}))
        ctl.advance(self.responses({'A':'return'}))
        self.assertEqual(ctl.inputs()['A']['legal_actions'],['stay'])
        with self.assertRaises(ValueError):ctl.advance(self.responses({'A':'inspect_03'}))

    def test_same_round_or_unseen_citations_rejected(self):
        ctl=self.controller();p=ctl.inputs();r=self.responses()
        r['A']['citations']=[p['B']['observation_id']]
        with self.assertRaises(ValueError):ctl.advance(r)
        r['A']['citations']=[];r['B']['citations']=[p['B']['observation_id']];ctl.advance(r)
        r=self.responses();r['A']['citations']=[p['B']['observation_id']];ctl.advance(r)

    def test_fixed_round_count_and_final_phase(self):
        ctl=self.controller()
        for _ in range(10):ctl.inputs();ctl.advance(self.responses())
        self.assertEqual(ctl.inputs()['A']['phase'],'final')
        with self.assertRaises(ValueError):ctl.advance(self.responses())

    def test_correct_guesses_without_observation_provenance_are_not_solved(self):
        truth=evaluate(self.world,self.task['bindings']);ctl=self.controller();ctl.inputs()
        f={'vote':truth['decision'],'status':'RESOLVED','package':truth['object_id'],'evidence':truth['evidence'],'citations':[]}
        report=score_trace(ctl,{a:copy.deepcopy(f) for a in AGENT_IDS},truth)
        self.assertTrue(report['majority_correct']);self.assertFalse(report['team_solved'])

    def test_missing_inspection_supports_deferral_but_not_team_success(self):
        truth=evaluate(self.world,self.task['bindings']);ctl=self.controller()
        for _ in range(10):ctl.inputs();ctl.advance(self.responses())
        ctl.inputs()
        f={'vote':'HOLD','status':'INSUFFICIENT','package':None,
           'evidence':{k:None for k in truth['evidence']},'citations':[]}
        report=score_trace(ctl,{a:copy.deepcopy(f) for a in AGENT_IDS},truth)
        self.assertFalse(report['team_solved'])
        self.assertTrue(all(r['appropriate_defer'] for r in report['agents'].values()))

    def test_malformed_final_citations_are_rejected(self):
        truth=evaluate(self.world,self.task['bindings']);ctl=self.controller();ctl.inputs()
        f={'vote':'HOLD','status':'RESOLVED','package':None,'evidence':{},'citations':[{}]}
        with self.assertRaisesRegex(ValueError,'Citations'):
            score_trace(ctl,{a:copy.deepcopy(f) for a in AGENT_IDS},truth)

    def test_visible_package_labels_are_accepted(self):
        truth=evaluate(self.world,self.task['bindings'])
        f={'vote':truth['decision'],'status':'RESOLVED','package':truth['object_id'].replace('pack_','PK'),'evidence':copy.deepcopy(truth['evidence']),'citations':[]}
        f['evidence']['package']=f['package']
        self.assertTrue(score({a:copy.deepcopy(f) for a in AGENT_IDS},truth)['team_solved'])

    def test_unknown_reference_and_disabled_package_fail_preflight(self):
        self.world['packages']['pack_1']['record_ref']='MISSING'
        with self.assertRaises((ValueError,KeyError)):validate_suite(self.base,self.tasks,self.cases,self.views)

    def test_disabled_distractor_and_unknown_agent_fail_preflight(self):
        self.base['objects']['pack_4']['enabled']=False
        with self.assertRaisesRegex(ValueError,'enabled'):validate_suite(self.base,self.tasks,self.cases,self.views)
        self.base['objects']['pack_4']['enabled']=True
        self.task['private_information']['D']='Unknown agent.'
        with self.assertRaisesRegex(ValueError,'private facts'):validate_suite(self.base,self.tasks,self.cases,self.views)

    def test_invalid_distractor_plan_fails_preflight(self):
        plan=next(iter(self.world['plans'].values()))
        course=next(iter(plan['courses']))
        plan['courses'][course]='MISSING'
        with self.assertRaisesRegex(ValueError,'product family'):validate_suite(self.base,self.tasks,self.cases,self.views)

    def test_source_mismatch_fails_preflight(self):
        self.base['objects']['pack_4']['surface']='dresser_top'
        with self.assertRaisesRegex(ValueError,'source'):validate_suite(self.base,self.tasks,self.cases,self.views)

    def test_triangle_box_crossing_without_contained_vertices(self):
        import numpy as np
        from check_clearance import triangles_intersect_box
        triangles=np.array([[[-2,0,0],[2,0,0],[0,2,0]],
                            [[-2,0,2],[2,0,2],[0,2,2]]])
        self.assertEqual(triangles_intersect_box(triangles,[.5,.5,.5]).tolist(),[True,False])

    def test_oriented_box_containment_contact_and_separation(self):
        import numpy as np
        from check_clearance import boxes_intersect
        a=np.eye(4); b=np.eye(4);b[:3,:3]*=.1
        self.assertTrue(boxes_intersect(a,[.5]*3,b,[.5]*3))
        b=np.eye(4);b[0,3]=1
        self.assertFalse(boxes_intersect(a,[.5]*3,b,[.5]*3))
        t=np.pi/4;b[:2,:2]=[[np.cos(t),-np.sin(t)],[np.sin(t),np.cos(t)]]
        self.assertTrue(boxes_intersect(a,[.5]*3,b,[.5]*3))
        b[0,3]=1.3
        self.assertFalse(boxes_intersect(a,[.5]*3,b,[.5]*3))

    def test_unknown_surface_fails_before_render(self):
        self.base['objects']['pack_1']['surface']='missing'
        with self.assertRaisesRegex(ValueError,'surface'):validate_suite(self.base,self.tasks,self.cases,self.views)

    def test_export_failure_preserves_existing_output(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);out=root/'out';out.mkdir();(out/'export.json').write_text('sentinel')
            with self.assertRaises(FileNotFoundError):
                export_suite(self.base,self.tasks,self.cases,self.views,[self.name],root/'missing',out)
            self.assertEqual((out/'export.json').read_text(),'sentinel')

    def test_export_does_not_overwrite_unmanaged_output(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);out=root/'out';out.mkdir();(out/'notes.txt').write_text('personal')
            with self.assertRaisesRegex(ValueError,'unmanaged'):
                export_suite(self.base,self.tasks,self.cases,self.views,[self.name],root/'images',out)


if __name__=='__main__':unittest.main()
