import numpy as np
from time import perf_counter

def saved_bd():
  """ Input by row to make it easier """
  b = np.array([
    [0,0,0,  0,0,0,  0,0,0],
    [0,0,0,  0,0,3,  0,8,5],
    [0,0,1,  0,2,0,  0,0,0],
    #
    [0,0,0,  5,0,7,  0,0,0],
    [0,0,4,  0,0,0,  1,0,0],
    [0,9,0,  0,0,0,  0,0,0],
    #
    [5,0,0,  0,0,0,  0,7,3],
    [0,0,2,  0,1,0,  0,0,0],
    [0,0,0,  0,4,0,  0,0,9],
    ])
  return b

b = saved_bd()

def conv_ibox(poss_b):
  #n_b = np.array([
  #  [
  #  [ b[0][0:3], b[1][0:3], b[2][0:3] ], 
  #  [ b[0][3:6], b[1][3:6], b[2][3:6] ], 
  #  [ b[0][6:9], b[1][6:9], b[2][6:9] ] ],
  #  [
  #  [ b[3][0:3], b[4][0:3], b[5][0:3] ], 
  #  [ b[3][3:6], b[4][3:6], b[5][3:6] ], 
  #  [ b[3][6:9], b[4][6:9], b[5][6:9] ] ],
  #  [
  #  [ b[6][0:3], b[7][0:3], b[8][0:3] ], 
  #  [ b[6][3:6], b[7][3:6], b[8][3:6] ], 
  #  [ b[6][6:9], b[7][6:9], b[8][6:9] ] ],
  #  ])
  resh_b = poss_b.reshape(3,3,3,3,10).transpose(0,2,1,3,4).reshape(9,9,10)
  return resh_b

#c = conv_ibox(b)
#print(np.array_equal(b,conv_ibox(c)))

def poss_b_setup(b):
  """ empty possible solutions board """
  poss_b = np.ones((b.shape+(10,)),dtype=bool)
  """ make mask and put it in """
  """ MASK IS FOR IF NO ANSWER!!!! """
  mask = b == 0
  poss_b_t = poss_b.transpose(2,0,1)
  poss_b_t[0] = mask
  poss_b = poss_b_t.transpose(1,2,0)
  """ deal with set values, so not (~) mask!! """
  poss_b[~mask] = np.zeros(poss_b[~mask].shape,dtype=bool)
  poss_b[~mask,b[~mask]] = True
  #print(poss_b)
  return poss_b

""" Logic part 1: find possible solutions ig """
def poss_sol(row): 
  """ assume shape = (9,10) """
  mask = row.transpose()[0]
  """ 0. if row is completed, we don care """
  if not np.any(mask):
    return row
  """ 1. or together the not masks """
  t_val = np.any(row[~mask],axis=0)
  """ 2. not the result """
  t_val = ~t_val
  """ 3. and with each empty one """
  row[mask] = row[mask] & t_val
  """ one liner """
  #row[mask] = row[mask] & ~np.any(row[~mask],axis=0)
  return row

poss_b = poss_b_setup(b)
#print(poss_b[0])
#print()
p_sol = poss_sol(poss_b[0])
#print(p_sol)

""" Logic part 2: update board and mask """
def upd_b(p_row):
  """ If there is only one space in row/col with that answer (H2) """
  t_sums = np.sum(p_row,axis=0)
  mask = t_sums == 1
  """ For loop """
  for num in range(1,len(mask)):
    if not mask[num]:
      continue
    new_r = np.zeros(p_row[0].shape,dtype=bool)
    new_r[num] = True
    p_row[np.argmax(p_row.transpose()[num])] = new_r
  
  """ If only one possible answer in space (H1b) """
  sums = np.sum(p_row,axis=1)
  mask = sums == 2
  p_row[mask,0] = False
  
  return p_row

#p_sol[2,2] = p_sol[6,2] = p_sol[7,2] = False
#print(p_sol.astype(int))
#print()
#print(upd_b(p_sol).astype(int))

def new_b(poss_b):
  b = np.argmax(poss_b,axis=-1)
  return b

""" for switching between states (completely unnecessary) """
def sw_bt_st(poss_b,typ,stg):
  """ type is what converting to, stage is to or fro """
  """ typ: 0 = row, 1 = ibox, 2 = col """
  if typ == 0:
    return poss_b
  if typ == 1:
    if stg == 0:
      return conv_ibox(poss_b)
    if stg == 1:
      return conv_ibox(poss_b)
  if typ == 2:
    if stg == 0:
      return poss_b.transpose(1,0,2)
    if stg == 1:
      return poss_b.transpose(1,0,2)

def logic_v2(b):
  """ pre loop setup """
  poss_b = poss_b_setup(b)
  count,count_same = 0,0
  while True:
    #print(count,count%3)
    #print(new_b(poss_b))
    """ Part 0: setup """
    old_poss_b = poss_b
    
    """ all parts together """
    poss__b = sw_bt_st(poss_b,(count%3),0)
    for ind,row in enumerate(poss__b):
      #print(poss__b[row].astype(int))
      row = poss_sol(row)
      #print(poss__b[row].astype(int))
      row = upd_b(row)
      poss__b[ind] = row
      #print(poss__b[row].astype(int))
      #print()
      """ Check for duplicates here, if so return err2 """
      maske = row.transpose()[0]
      #print(~maske)
      #print(row[~maske].shape[0] != np.unique(row[~maske]).shape[0])
      n_row = new_b(row)
      #print("n_row",n_row)
      if n_row[~maske].shape[0] != np.unique(n_row[~maske]).shape[0]:
        #print("duplicate number")
        return False, "err2"
    poss_b = sw_bt_st(poss__b,(count%3),1)
    count += 1
    #print(poss__b[0])
    #print()
    #print(poss_b[0].astype(int))
    #print()
    
    #poss_b[0,0] = np.zeros(10)
    #poss_b[0,0,0] = True
    
    """ check for error 2 """
    sums = poss_b.sum(axis=-1)
    mask = poss_b.transpose(2,0,1)[0]
    #print(sums)
    #print(mask)
    #print(sums[mask])
    if np.any(sums[mask] == 1):
      #print("exhausted all possibilities")
      return False,"err2"
    
    """ Part -1: check for if done """
    """ If solution found """
    if not np.any(poss_b.transpose()[0]):
      return True, new_b(poss_b)
    """ If no more progress to be made """
    if (poss_b==old_poss_b).all():
      count_same += 1
    """ number of counts can be calibrated? future me problem """
    if count_same > 3:
      #print("No more progress to be made")
      return None, poss_b

#a,c = logic_v2(poss_b_setup(b))
#print(a,c)
#print(new_b(c))

""" basic framework for the logic """
def logic(b,poss_b=None):
  """ Some flexibility for other sizes in the future """
  """ For now, we assume regular board ig? """
  in_l, out_l = 3,3
  if poss_b == None:
    poss_b = poss_b_setup(b)
  #print(new_b(poss_b))
  """ Test area """
  #test = poss_sol(poss_b[0])
  #print(test)
  #return
  count = 0
  while True:
    """ Part 0: setup """
    old_poss_b = poss_b
    
    """ Part 1: by row ig """
    for i in range(poss_b.shape[0]):
      poss_b[i] = poss_sol(poss_b[i])
    poss_b = upd_b(poss_b)
    """ check for error 2 """
    sums = poss_b.sum(axis=-1)
    mask = poss_b.transpose(2,0,1)[0]
    #print(sums)
    #print(mask)
    #print(sums[mask])
    if np.any(sums[mask] == 1):
      return "err2"
    
    """ Part 2: by inner box """
    ibox_b = conv_ibox(poss_b)
    for i in range(ibox_b.shape[0]):
      ibox_b[i] = poss_sol(ibox_b[i])
    poss_b = conv_ibox(ibox_b)
    poss_b = upd_b(poss_b)
    
    """ Part 3: by column """
    col_b = poss_b.transpose(1,0,2)
    for i in range(col_b.shape[0]):
      col_b[i] = poss_sol(col_b[i])
    poss_b = col_b.transpose(1,0,2)
    poss_b = upd_b(poss_b)
    
    """ Part -1: check for if done """
    """ If solution found """
    if not np.any(poss_b.transpose()[0]):
      break
    """ If no more progress to be made """
    if (poss_b==old_poss_b).all():
      break
  print(new_b(poss_b))
  return poss_b

#logic(b)

def solve_b(b):
  #print(new_b(poss_b))
  
  """ Do logic, check for finish condition """
  stts, poss_b = logic_v2(b)
  #print(stts,poss_b)
  if stts == True:
    return stts,poss_b
  if stts == False:
    return stts,"err2"
  
  #print("No solution found in logic.")
  #print(poss_b_n[1].astype(int))
  
  """ Recursion part - no solution found, prep for next cycle """
  """ First, take the first empty space """
  mask = poss_b.transpose(2,0,1)[0]
  #print(mask)
  pos = np.argmax(mask)
  #print(pos)
  poss_l = poss_b[pos//9,pos%9]
  p_nums = np.where(poss_l == 1)[0]
  n_bd = new_b(poss_b)
  #print("poss_l",poss_l)
  #print("p_nums",p_nums)
  #print("p_nums[1:]",p_nums[1:])
  """ Guess answer, then recurse (idk the proper verb) """
  for p in p_nums[1:]:
    #print("new_b(poss_b)",new_b(poss_b))
    #poss_b_n = deepcopy(poss_b)
    #poss_b_n[pos//9,pos%9] = np.zeros(poss_l.shape,dtype=bool)
    #poss_b_n[pos//9,pos%9,p] = True
    #print(new_b(poss_b_n))
    #sts,sol = solve_b(new_b(poss_b_n))
    n_bd[pos//9,pos%9] = p
    sts,sol = solve_b(n_bd)
    if sts:
      return sts,sol
  """ No solution found: return error 3?? """
  return False,"err3"

def main():
  start = perf_counter()
  b = saved_bd()
  #b = np.zeros([9,9],dtype=int)
  sts,sol = solve_b(b)
  #print(sts,sol)
  if sts:
    print(sol)
  elif not sts:
    if sol == "err2":
      print("Error 2: problem with logic?")
    elif sol == "err3":
      print("Error 3: problem with guessing?")
  overall_time = perf_counter() - start
  print(f"Calculation took {overall_time} seconds total.")
  return

main()