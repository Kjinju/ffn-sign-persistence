import json
from pathlib import Path
import shutil
import unittest
from unittest.mock import patch
from uuid import uuid4

import torch
from torch.nn import functional as F

import experiment as exp
from ffn_data import WindowDataset, load_metadata


class WorkflowTests(unittest.TestCase):
    def test_loss_weights_valid_targets_across_unequal_batches(self):
        model = torch.nn.Embedding.from_pretrained(torch.tensor([[0., 0.], [0., 3.], [2., 0.]]))
        inputs = torch.tensor([[1, 1], [2, 0]])
        targets = torch.tensor([[1, 1], [1, 0]])
        batches = zip(inputs.split(1), targets.split(1))
        stats = exp.run_pass(model, batches, 3, torch.device('cpu'))
        expected = F.cross_entropy(model(inputs).flatten(0, 1), targets.flatten(), ignore_index=0)
        self.assertAlmostEqual(stats['loss'], expected.item(), places=6)
        self.assertEqual(stats['tokens'], 3)

    def test_resume_and_final_evaluation_through_cli(self):
        root = Path.cwd() / ('ffn-workflow-test-' + uuid4().hex)
        root.mkdir()
        self.addCleanup(shutil.rmtree, root)
        threads = torch.get_num_threads()
        torch.set_num_threads(1)
        self.addCleanup(torch.set_num_threads, threads)
        data_dir, run_dir = root / 'data', root / 'run'
        for name, titles in [('train', range(12)), ('dev', range(30, 32))]:
            articles = [{'title': f'기사 {i}', 'paragraphs': [{'context': f'가나다 {i}'}]} for i in titles]
            (root / f'{name}.json').write_text(json.dumps({'data': articles}), encoding='utf-8')
        args = ['--data-dir', str(data_dir), '--run-dir', str(run_dir), '--device', 'cpu']
        exp.main(['prepare', *args, '--train-json', str(root / 'train.json'), '--dev-json', str(root / 'dev.json')])
        original = exp.run_pass
        updates = 0

        def interrupt_epoch_two(*a, **kw):
            nonlocal updates
            if kw.get('optimizer') is not None:
                updates += 1
                if updates == 2:
                    raise InterruptedError('simulated training interruption')
            return original(*a, **kw)

        with patch.object(exp, 'run_pass', new=interrupt_epoch_two):
            with self.assertRaises(InterruptedError):
                exp.main(['train', *args])
        with patch.object(exp, 'WindowDataset', side_effect=AssertionError('test data opened early')):
            with self.assertRaisesRegex(ValueError, '9개'):
                exp.main(['evaluate', *args])

        exp.main(['run', *args])
        training = exp.read_json(run_dir / 'training.json')
        meta = load_metadata(data_dir)
        self.assertEqual(len(training), 9)
        for record in training:
            self.assertEqual([h['epoch'] for h in record['history']], [1, 2, 3])
            for h in record['history']:
                for split in ('train', 'val'):
                    self.assertEqual(h[split]['tokens'], meta['splits'][split]['targets'])
                    self.assertEqual(h[split]['batches'], 1)
        summary = exp.read_json(run_dir / 'summary.json')
        self.assertEqual(summary['test_tokens_per_record'], meta['splits']['test']['targets'])
        self.assertEqual(len(summary['c_scale_by_layer']), 12)
        self.assertTrue((run_dir / 'report.md').is_file())
        with patch.object(exp, 'run_pass', side_effect=AssertionError('repeated final evaluation')):
            exp.main(['evaluate', *args])

        # Compare the interrupted model against an uninterrupted run from its original seed.
        baseline = root / 'baseline'
        plan_id = exp.bind_plan(baseline, meta, create=True)
        exp.initialize_seed(baseline, meta, plan_id, 11)
        device = torch.device('cpu')
        exp.train_variant(baseline, meta, plan_id, WindowDataset(data_dir, 'train'), WindowDataset(data_dir, 'val'),
                          11, 'A', device, exp.runtime_info(device))
        resumed = exp.load_checkpoint(run_dir, 11, 'A', plan_id, final=True)
        reference = exp.load_checkpoint(baseline, 11, 'A', plan_id, final=True)
        self.assertEqual(resumed['history'], reference['history'])
        for key in reference['weights']:
            self.assertTrue(torch.equal(resumed['weights'][key], reference['weights'][key]), key)


if __name__ == '__main__':
    unittest.main()
