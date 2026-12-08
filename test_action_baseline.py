import unittest
from action_baseline import select_action
from demo import calculate_metrics


def x(hand, melds=None):
    return {'hand':hand,'public_counts_34':[0]*34,'melds':[melds or [],[],[],[]]}


class PolicyTests(unittest.TestCase):
    def test_hu_priority(self):
        actions=[{'type':'pass'},{'type':'ron','tile':'1m','target':1}]
        self.assertEqual(select_action({},actions)[0],1)

    def test_decline_call(self):
        actions=[{'type':'pon','tile':'E','consumed':['E','E'],'target':1},{'type':'pass'}]
        self.assertEqual(select_action({},actions)[0],1)

    def test_closed_hand(self):
        hand=['1m','2m','3m','1p','2p','3p','1s','2s','3s','E','E','E','P','9s']
        actions=[{'type':'discard','tile':t} for t in sorted(set(hand))]
        i,info=select_action(x(hand),actions)
        self.assertEqual(actions[i]['tile'],'9s')
        self.assertEqual((info['shanten_after'],info['ukeire']),(0,3))

    def test_open_hand_legal_mask_and_shanten(self):
        hand=['1p','2p','3p','1s','2s','3s','E','E','E','P','9s']
        # Only two discards permitted by the externally computed legal mask.
        actions=[{'type':'discard','tile':'9s'},{'type':'discard','tile':'1p'}]
        i,info=select_action(x(hand,[{'type':'chi'}]),actions)
        self.assertEqual(i,0); self.assertEqual(info['shanten_after'],0)

    def test_riichi_preference(self):
        hand=['1m','2m','3m','1p','2p','3p','1s','2s','3s','E','E','E','P','9s']
        actions=[{'type':'discard','tile':'9s'},{'type':'riichi_discard','tile':'P'}]
        self.assertEqual(select_action(x(hand),actions)[0],1)

    def test_metrics_distinguish_type_from_exact(self):
        rows=[]
        for true,pred,exact in [('discard','discard',0),('pon','pass',0),('ron','ron',1)]:
            rows.append({'true_type':true,'pred_type':pred,'exact_correct':exact,
                         'prediction_is_legal':True,'num_legal_actions':2,
                         'game_id':'g','decision_type':'fixture'})
        m=calculate_metrics(rows)
        self.assertAlmostEqual(m['exact_action_accuracy'],1/3)
        self.assertAlmostEqual(m['action_type_accuracy'],2/3)
        self.assertAlmostEqual(m['macro_f1_supported_types'],2/3)
        self.assertAlmostEqual(m['macro_f1_fixed_11_types'],2/11)
        self.assertEqual(m['per_action_type']['pon']['recall'],0)


if __name__=='__main__': unittest.main()
