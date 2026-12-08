"""CPU simulator, known-risk, frozen-map and restart regression checks."""
from __future__ import annotations

import json
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

from experiments.appearance import runtime as rt
from experiments.appearance import stress


class StressTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        rt.ensure(rt.ROOT/'outputs/appearance'/'smoke')
        cls.plan = stress.proposal()
        cls.B = np.asarray(cls.plan['model']['shared_error_covariance'])
        cls.N = np.asarray(cls.plan['model']['readout_noise_covariance'])

    def cell(self, mechanism='gain_rotation', delta=.5, G=33, n=128,
             angle='ordinary', L=2.):
        return next(c for c in stress.cases(self.plan)
                    if (c['mechanism'],c['delta'],c['G'],c['n_train'],c['angle_law'],c['declared_L'])
                    == (mechanism,delta,G,n,angle,L))

    def test_frozen_grid_and_balanced_budget_accounting(self):
        cells = stress.cases(self.plan)
        self.assertEqual(len(cells),80)
        self.assertEqual(len(cells)*len(self.plan['seeds']),400)
        self.assertEqual(len({c['case_id'] for c in cells}),len(cells))
        totals = {}
        for c in cells:
            self.assertGreaterEqual(c['n_train'],16)
            self.assertGreaterEqual(c['n_validation'],2)
            self.assertIn(0.,stress.geometry(c)['grid'])
            for panel in c['panels']:
                if panel['budget'] == 'approximately_fixed_total':
                    totals[c['G']] = c['n_train']*c['G']
                    self.assertEqual(c['n_validation'],4224//c['G'])
        self.assertEqual(totals,{9:4221,17:4216,33:4224,65:4160})
        self.assertLess(max(4224-v for v in totals.values())/4224,.016)
        self.assertEqual(len(stress.smoke_cases(self.plan)),4)

    def test_generator_centering_covariance_and_bounded_physical_noise(self):
        c = self.cell()
        n = 60000
        xi,e,nu = stress._components(73000,c,'unit_moments',n,self.B,self.N)
        self.assertLessEqual(np.max(np.sum(xi*xi/[1+c['delta'],1-c['delta']],axis=1)),4.+1e-12)
        np.testing.assert_allclose(xi.mean(0),0.,atol=.018)
        np.testing.assert_allclose(np.cov(xi,rowvar=False),np.diag([1.5,.5]),atol=.025)
        np.testing.assert_allclose(np.cov(e,rowvar=False),self.B,atol=.002)
        np.testing.assert_allclose(np.cov(nu,rowvar=False),self.N,atol=.0015)
        np.testing.assert_allclose(e.T@nu/n,0.,atol=.002)
        np.testing.assert_allclose(xi.T@e/n,0.,atol=.009)
        world = stress.geometry(c)
        source = 25
        observed = e+world['gain'][source]*stress.mv(world['Q'][source],xi)+nu
        np.testing.assert_allclose(np.cov(observed,rowvar=False),
                                   self.B+self.N+world['D'][source],atol=.04)

    def test_disjoint_splits_shared_targets_and_no_source_alternatives(self):
        c = self.cell(n=16)
        factual = stress.factual_arrays(73000,c,self.B,self.N)
        evaluation = stress.evaluation_arrays(73000,c,self.B,self.N,128,16)
        self.assertFalse(set(factual['train_event_ids']) & set(factual['validation_event_ids']))
        self.assertFalse(set(factual['train_event_ids']) & set(evaluation['event_ids']))
        self.assertFalse(set(factual['validation_event_ids']) & set(evaluation['event_ids']))
        self.assertFalse(np.any(evaluation['a'][:,None] == evaluation['b']))
        self.assertTrue(all(len(set(row))==16 for row in evaluation['b']))
        xi,e,nu = stress._components(73000,c,'test',128,self.B,self.N)
        world = stress.geometry(c)
        a,b = evaluation['a'],evaluation['b']
        np.testing.assert_allclose(evaluation['observed'],
             e+world['gain'][a,None]*stress.mv(world['Q'][a],xi)+nu,atol=1e-13)
        np.testing.assert_allclose(evaluation['target'],
             e[:,None]+world['gain'][b,None]*stress.mv(world['Q'][b],xi[:,None]),atol=1e-13)

    def test_winding_alias_and_declared_bound_pairing(self):
        proper = self.cell('rotation',.5,9,128,'winding',13.)
        wrong = self.cell('rotation',.5,9,128,'winding',2.)
        world = stress.geometry(proper)
        np.testing.assert_allclose(world['D'],np.broadcast_to(world['D'][0],world['D'].shape),atol=1e-13)
        np.testing.assert_allclose(world['Q'][1]@world['Q'][0].T,-np.eye(2),atol=1e-13)
        self.assertGreater(13.*np.diff(world['grid']).min(),np.pi/2)
        self.assertLess(2.*np.diff(world['grid']).max(),np.pi/2)
        a = stress.factual_arrays(73001,proper,self.B,self.N)
        b = stress.factual_arrays(73001,wrong,self.B,self.N)
        np.testing.assert_array_equal(a['train'],b['train'])
        np.testing.assert_array_equal(a['validation'],b['validation'])
        qa = stress.evaluation_arrays(73001,proper,self.B,self.N,32,16)
        qb = stress.evaluation_arrays(73001,wrong,self.B,self.N,32,16)
        np.testing.assert_array_equal(qa['target'],qb['target'])
        self.assertEqual(qa['b'].shape,(32,8))

    def test_known_moment_risk_matches_sampling_and_linear_optimum(self):
        c = self.cell()
        moments = stress.exact_moments(c,self.B,self.N)
        G = c['G']
        identity = np.broadcast_to(np.eye(2),(G,G,2,2))
        oracle = moments['oracle_known_moments']
        exact_identity = stress.analytic_loss(identity,moments)
        exact_oracle = stress.analytic_loss(oracle,moments)
        self.assertTrue(np.all(exact_oracle <= exact_identity+1e-12))
        # At same action the target includes e while fresh readout noise is excluded.
        source = 5
        np.testing.assert_allclose(oracle[source,source],
            (self.B+stress.geometry(c)['D'][source])@np.linalg.inv(moments['source'][source]),atol=1e-13)
        data = stress.evaluation_arrays(73004,c,self.B,self.N,12000,4)
        a,b = data['a'][:,None],data['b']
        for mapping in (identity,oracle):
            squared = np.sum((stress.mv(mapping[a,b],data['observed'][:,None])-data['target'])**2,axis=-1)
            expected = stress.analytic_loss(mapping,moments)[a,b]
            # Cluster by event because all alternatives share xi,e,nu.
            event_difference = (squared-expected).mean(axis=1)
            se = event_difference.std(ddof=1)/np.sqrt(len(event_difference))
            self.assertLess(abs(event_difference.mean()),6*se+1e-10)

    def test_public_barrier_checkpoint_resume_and_corruption_rejection(self):
        original_art = rt.ART
        with tempfile.TemporaryDirectory(prefix='stress-tests-',dir=original_art) as temporary:
            rt.ensure(Path(temporary))
            c = stress.smoke_cases(self.plan)[1]
            seed = self.plan['smoke']['seed']
            name = f"stress_{c['case_id']}_s{seed}"
            public = rt.ART/'stress'/'public'/(name+'.npz')
            freeze = rt.ART/'stress'/'public'/(name+'_frozen.json')
            identity = rt.ART/'stress'/'manifests'/(name+'_identity.json')
            original_evaluation = stress.evaluation_arrays

            def verify_barrier(*args,**kwargs):
                self.assertTrue(public.is_file())
                self.assertTrue(freeze.is_file())
                state = json.loads(identity.read_text())
                rt.verify_committed(state)
                self.assertIn(str(public.relative_to(rt.ART)),state['committed_files'])
                self.assertIn(str(freeze.relative_to(rt.ART)),state['committed_files'])
                frozen = json.loads(freeze.read_text())
                self.assertFalse(frozen['counterfactual_targets_seen_for_fitting'])
                return original_evaluation(*args,**kwargs)

            try:
                # Crash at the first scoring boundary: public maps must remain committed.
                with mock.patch.object(stress,'evaluation_arrays',side_effect=RuntimeError('injected score interruption')):
                    with self.assertRaisesRegex(RuntimeError,'injected score interruption'):
                        stress.run_case(seed,c,self.plan,smoke=True)
                self.assertTrue(public.is_file())
                before = rt.digest(public)
                with mock.patch.object(stress,'fit_baselines',side_effect=AssertionError('resume attempted refit')):
                    with mock.patch.object(stress,'fit_adaptive',side_effect=AssertionError('resume attempted refit')):
                        with mock.patch.object(stress,'evaluation_arrays',side_effect=verify_barrier):
                            complete = stress.run_case(seed,c,self.plan,smoke=True)
                self.assertEqual(complete['status'],'complete')
                self.assertEqual(before,rt.digest(public))
                self.assertEqual(len(complete['metrics']),len(stress.PUBLIC_METHODS)+len(stress.ORACLE_METHODS))
                with mock.patch.object(stress,'fit_baselines',side_effect=AssertionError('completed refit')):
                    stress.run_case(seed,c,self.plan,smoke=True)
                report = rt.ART/'stress'/'reports'/(name+'.json')
                report.write_text(report.read_text()+' ')
                with self.assertRaisesRegex(RuntimeError,'Committed checkpoint changed'):
                    stress.run_case(seed,c,self.plan,smoke=True)
            finally:
                rt.ensure(original_art)


