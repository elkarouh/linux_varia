# ALL DYNAMIC PROGRAMMING PROBLEMS CAN BE TRANSFORMED INTO SHORTEST-PATH PROBLEMS
# UNDER THE CONDITION THAT for each decision, there is only ONE next state  !!!
# THIS IS NOT THE CASE FOR e.g. REINFORCEMENT PROBLEM where a decision can lead
# to several states with a probability = uncertain states, VALUE ITERATION must
# be used to find a policy (best action in every state!) !!!

ANY=type('',(),{'__eq__':lambda i,_: 1})()
import heapq
class PriorityQueue(list):
    def push(self, item):
        heapq.heappush(self,  item)
    def pop(self):
        return heapq.heappop(self)
class FifoQueue(list):
    def push(self,item):
        self.append(item)
    def pop(self):
        return super(FifoQueue,self).pop(0)
class LifoQueue(list):
    def push(self,item):
        self.append(item)

# shortest path enhanced to handle optimisation problems (including dynamic programming problems)
class Optimizer:
    def __init__(self,offset=0):
        self.offset=offset # needed when you have negative costs, CAVEAT works only when all possible solutions have same length!!!
        self.decision_path=[] # all past decisions, useful in some problems !
        self.start_state=None
    def get_state(self,past_decisions):
        raise Exception("Please override, return the state resulting from the past decisions")
    def get_next_decisions(self,current_state):
        raise Exception("Please override, return a list of tuples (decision,cost_of_decision)")
    def get_heuristic_cost(self,current_state):
        # estimate of cost from current state to end state
        return 0
    def cost_operator(self, accumulated, cost_succ):
        # the operator should increase the path length !!!!!!!!!!!!!!!!!
        # by default, we use addition, override if you want something else
        cost_succ+= self.offset
        assert cost_succ >=0, "All costs must be positive, rerun with offset!"
        return accumulated+cost_succ
    def hcost_operator(self, past_cost, current_state):
        # past_cost= cost from start state to current state
        return past_cost+self.get_heuristic_cost(current_state)
    def real_cost(self,cost):
        return cost-(self.offset*len(self.decision_path))
    def shortest_path(self,start_state,end_state,allsolutions=True):
        self.start_state=start_state
        #The fringe (aka the open list) is a Priority queue
        fringe = PriorityQueue([(0,0,[])])  # Heap of (heuristic cost,path).
        visited = []       # Visited states. (aka the closed list)
        while fringe:
            _, cost, path = fringe.pop() # heuristic cost only for ordering
            current_state= self.get_state(path) if path else start_state
            if not allsolutions and current_state in visited:
                continue
            self.decision_path=path # can be useful for get_next_decisions
            visited.append(current_state)
            if current_state==end_state:
                yield self.real_cost(cost),path
            for new_decision,new_cost in self.get_next_decisions(current_state):
                new_path=path+[new_decision]
                next_state=self.get_state(new_path)
                new_cost=self.cost_operator(cost,new_cost)
                hcost=self.hcost_operator(new_cost, next_state)
                if next_state not in visited:
                    fringe.push((hcost,new_cost,new_path))
    def is_end_state(self,state):
        if state==self.end_state:
            return True
        return False
    def visit_state(self,state):
        print ("state=",state)
    def traverse(self,start_state,fringetype=PriorityQueue, limit=100000):
        fringe = fringetype([(0, [])])  # Heap of (cost, path).
        visited = []       # Visited states. (aka the closed list)
        while fringe:
            cost, path = fringe.pop()
            if len(path)>=limit: # this is for depth-first search
                return []
            current_state= self.get_state(path) if path else start_state
            if current_state in visited: continue
            self.visit_state(current_state)
            if self.is_end_state(current_state):return self.real_cost(cost),path
            visited.append(current_state)
            for (new_decision,cost_succ) in self.get_next_decisions(current_state):
                new_path=path+[new_decision]
                next_state=self.get_state(new_path) # determine the successor state
                if next_state not in visited:
                    fringe.push((cost+cost_succ,new_path))
        return [] # the fringe is empty==> failure
    def breadfirst_search(self,start,end):
        return self.traverse(start,end,FifoQueue)
    def depthfirst_search(self,start,end,limit=100000):
        return self.traverse(start,end,LifoQueue,limit)
    def iterative_deepening(self,start,end):
        for limit in range(1,100):
            solution=self.traverse(start,end,LifoQueue,limit)
            if solution:
                return solution
        return []
    def longest_path_min(self,end_state,excluded_lengths=[]):
        # the trick here is to use the shortest path algorithm by negating the cost and
        # adding an offset to make them positive (otherwise gives wrong results)
        OFFSET=1000
        fringe = PriorityQueue([(0, [],self.start_state)])  # Heap of (revenue, path,state). The fringe (aka the open list)
        visited = {}       # Visited states. (aka the closed list)
        solution=0,None
        while fringe:
            #print ('FOUND NOT HANDLED',fringe)
            cost, path,current_state = fringe.pop()
            realrevenue=len(path)*OFFSET-cost
            if current_state in visited:
                if realrevenue<=visited[current_state]:
                    continue
            visited[current_state]=realrevenue
            if current_state == end_state:
                return realrevenue,path
            #print ('expanding node: ',current_state)
            for (new_decision, revenue_succ) in self.get_next_decisions(current_state): # for each of the successors
                new_path=path+[new_decision]
                next_state=self.get_state(new_path) # determine the successor state
                cost_succ=-revenue_succ+OFFSET # negate the revenue and add offset to make it positive
                assert cost_succ > 0,  "PLEASE INCREASE VALUE OF OFFSET!!!!"
                new_cost=cost+cost_succ
                newrealrevenue=len(new_path)*OFFSET-new_cost
                if len(new_path) in excluded_lengths and next_state==end_state: # exclude this path length
                    new_cost+=100000
                if next_state not in visited:
                    fringe.push((new_cost, new_path,next_state))
                else:
                    if newrealrevenue>visited[next_state]:
                        fringe.push((new_cost, new_path,next_state))
        return solution
    def longest_path(self,start_state,end_state,max_path_length=1000):
        self.start_state=start_state
        revenue,path=self.longest_path_min(end_state)
        if path is None: return 0,None
        lenpath=len(path)
        excluded=set([lenpath])
        while True:
            newrevenue,newpath=self.longest_path_min(end_state,excluded)
            if len(newpath)<=len(path): break
            if len(newpath)> max_path_length:break
            excluded.add(len(newpath))
            if newrevenue>revenue:
                revenue=newrevenue
                path=newpath
        return revenue,path

############################################# TESTING ########################################################
# TODO: implement the least-square segmentation problem.
# TODO: implement Kalman filter (a special case of HMM)!!!
# TO DO: detect cycles in longest path
# TODO: implement Bellman-Ford for negative costs
##############################################################
##############################################################
if __name__ == "__main__":
    class MyOptimizer(Optimizer):
        G = {
            's':[('u',10),('x',5)],
            'u':[('v',1),('x',2)],
            'v':[('y',4)],
            'x':[('u',3),('v',9),('y',2)],
            'y':[('s',7),('v',6)]
        }
        def get_state(self,past_decisions): # return the state corresponding to the decision path
            return past_decisions[-1]
        def get_next_decisions(self,curr_state):
            # return the possible decisions with associated cost
            return self.G[curr_state] if curr_state in self.G else []

    ############################################################################
    #print ('==========Shortest========================')
    op= MyOptimizer()
    #for solution in  op.shortest_path('s','v'): print solution
    #print ("=========================================")
    #for solution in op.shortest_path('s','s'): print solution  # end state == start state
    #for solution in op.shortest_path('s','vrrrr'): print solution  # end state non extant
    #print ('==========Longest========================')
    #print longest_path_min('v',successors,getstate,[2])  #DOES NOT WORK , CYCLES!!!!!!!!!!!!!!!!!!!!!
    #CONTAINS CYCLES, set a limit of 4 on the solution length!!!!!!!!!!!!!!!!!!!!!
    solution=op.longest_path('s','v',4)
    print (solution)

     ############################################################
    ############################################################
    # ANOTHER EXAMPLE FROM DYNAMIC PROGRAMMING TUTORIAL
    class MyOptimizer2(Optimizer):
        G = {
            'a':[('b',2),('c',4),('d',3)],
            'b':[('e',7),('f',4),('g',6)],
            'c':[('e',3),('f',2),('g',4)],
            'd':[('e',4),('f',1),('g',5)],
            'e':[('h',1),('i',4)],
            'f':[('h',6),('i',3)],
            'g':[('h',3),('i',3)],
            'h':[('j',3)],
            'i':[('j',4)]
                }
        def get_state(self,past_decisions): # return the state corresponding to the decision path
            return past_decisions[-1]
        def get_next_decisions(self,curr_state):
            # return the possible decisions with associated cost
            return self.G[curr_state] if curr_state in self.G else []

    print ('=======SHORTEST===========================')
    op= MyOptimizer2()
    #for solution in op.shortest_path('a','j'): print solution
    #for solution in op.shortest_path('a','jjjjjjj'): print solution
    #print ('==================================')
    print ('==========Longest OOOOOOOOOOOO========================')
    solution= op.longest_path('a','j')
    print (solution)

    ######################################################
    #  Rod Cutting problem
    # https://medium.com/@@pratikone/dynamic-programming-for-the-confused-rod-cutting-problem-588892796840
    """
    You are given a rod of size n >0, it can be cut into any number of
    pieces k (k ≤ n). Price for each piece of size i is represented as p(i)
    and maximum revenue from a rod of size i is r(i) (could be split into
    multiple pieces). Find r(n) for the rod of size n.
    """
    # There are up to n decisions to take : how much pieces shall be cut
    # there are as many stages as there are decisions
    # the state is the tuple (stage,size_yet_to_spend)
    # the start state is (0,size)
    # the end state is (ANY,0)
    # THIS IS A MAXIMISATION PROBLEM (we must maximise the revenue with cost<=5 million)
    ROD_SIZE=5
    class RodCutting(Optimizer):
        problem={'size 1': (1,1), # decision => cost,revenue
                 'size 2': (2,5),
                 'size 3': (3,8),
                 'size 4': (4,9),
                 'size 5': (5,10),
                 'size 6': (6,17),
                 'size 7': (7,17),
                 'size 8': (8,20),
                 'size 9': (9,24),
                 'size 10': (10,30),
                  }
        def get_state(self,past_decisions): # return the state corresponding to the decision path
            decision_path=list(filter(lambda x:x is not None,past_decisions)) #REMOVE ?
            stage=len(decision_path)
            size_yet_to_spend=ROD_SIZE-sum([self.problem[decision][0] for decision in decision_path])
            return stage,size_yet_to_spend
        def get_next_decisions(self,current_state):
            # return a list of (possible decisions,cost) for the current state
            stage,size_yet_to_spend=current_state
            possible_choices= [(choice,value[1]) for choice,value in self.problem.items()
                                    if value[0]<=size_yet_to_spend]
            return possible_choices

    print ('=======ROD CUTTING PROBLEM===========================')
    op= RodCutting()
    mystartstate=(0,ROD_SIZE) # stage=0, size_yet_to_spend=ROD_SIZE
    myend_state=(ANY,0)
    solution= op.longest_path(mystartstate,myend_state) #
    print (solution)
    print ('==================================')
    #raise SystemExit
    ######################################################
    #  First example from Michael Trick tutorial: capital budgeting problem
    """
    A corporation has $5 million to allocate to its three plants for possible expansion.
    Each plant has submitted a number of proposals on how it intends to spend the money.
    Each proposal gives the cost of the expansion (c) and the total revenue expected (r).
    The following table gives the proposals generated:
                plant1      plant2      plant3
            cost  revenue   cost    revenue cost    revenue
    proposal 1:  0      0         0     0         0     0
    proposal 2:  1      5         2     8         1     4
    proposal 3:  2      6         3     9         -     -
    proposal 4:  -      -         4     12        -     -

            Table 1: Investment Possibilities

    Each plant will only be permitted to enact one of its proposals.
    The goal is to maximize the firm's revenues resulting from the allocation of the $5 million.
    We will assume that any of the $5 million we don't spend is lost.
    """
    # There are 3 decisions to take : how much to give to each plant
    # there are as many stages as there are decisions
    # the state is the tuple (stage,capital_yet_to_spend)
    # the start state is (0,5)
    # the end state is (3,0)
    # THIS IS A MAXIMISATION PROBLEM (we must maximise the revenue with cost<=5 million)
    class CapitalBudgeting(Optimizer):
        problem={'plant1-proposal 1': (0,0), # cost, revenue
                 'plant1-proposal 2':(1,5),
                 'plant1-proposal 3':(2,6),
                 'plant2-proposal 1': (0,0),
                 'plant2-proposal 2':(2,8),
                 'plant2-proposal 3':(3,9),
                 'plant2-proposal 4':(4,12),
                 'plant3-proposal 1': (0,0),
                 'plant3-proposal 2':(1,4)
                  }
        def get_state(self,past_decisions): # return the state corresponding to the decision path
            decision_path=[decision for decision in past_decisions if decision is not None] # REMOVE THIS
            stage=len(decision_path)
            capital_yet_to_spend=5-sum([self.problem[decision][0] for decision in decision_path])
            return stage,capital_yet_to_spend
        def get_next_decisions(self,current_state):
            # return a list of (possible decisions,cost) for the current state
            stage,capital_yet_to_spend=current_state
            if stage==0: # decision for plant 1
                possible_choices={  'plant1-proposal 1': (0,0), # cost, revenue
                                'plant1-proposal 2':(1,5),
                                'plant1-proposal 3':(2,6)
                            }
            elif stage==1:# decision for plant 2
                possible_choices={  'plant2-proposal 1': (0,0), # cost, revenue
                                'plant2-proposal 2':(2,8),
                                'plant2-proposal 3':(3,9),
                                'plant2-proposal 4':(4,12)
                            }
            elif stage==2:# decision for plant 2
                possible_choices={  'plant3-proposal 1': (0,0), # cost, revenue
                                'plant3-proposal 2':(1,4)
                            }
            else:
                return []
            allowed_decisions =[(decision,possible_choices[decision][1])
                      for decision in possible_choices
                          if possible_choices[decision][0] <= capital_yet_to_spend]
            return allowed_decisions

    print ('=======ALLOCATION PROBLEM===========================')
    op= CapitalBudgeting()
    mystartstate=(0,5) # stage=0, capital_yet_to_spend=5
    myend_state=(3,0)
    solution=op.longest_path(mystartstate,myend_state) #
    print (solution)
    print ('==================================')
    ###################################################################
    #The Knapsack Problem.
    '''
    The knapsack problem is a particular type of integer program with just one constraint.
    Each item that can go into the knapsack has a size and a benefit. The knapsack has a certain capacity.
    What should go into the knapsack so as to maximize the total benefit? As an example,
    suppose we have three items as shown in following table, and suppose the capacity of the knapsack is 5.
     Item    Weight      benefit
        1       2       65
        2       3       80
        3       1       30 '''
    # There are 3 decisions to take : how much to take from each item
    # there are as many stages as there are decisions
    # the state is the tuple (stage,free_knapsack_capacity)
    # the start state is (0,5)
    # the end state is (3,0)
    # THIS IS A MAXIMISATION PROBLEM (we must maximise the revenue)
    class Knapsack(Optimizer):
        problem={'item 1': (2,65), # weight, benefit
                'item 2':(3,80),
                'item 3':(1,30)
                  }
        def get_state(self,past_decisions): # return the state corresponding to the decision path
            decision_path=[decision for decision in past_decisions if decision is not None] # REMOVE THIS
            stage=len(decision_path)
            free_knapsack_capacity=5
            for i,decision in enumerate(decision_path):
                if i==0:
                    weight=self.problem['item 1'][0]
                elif i==1:
                    weight=self.problem['item 2'][0]
                else:
                    weight=self.problem['item 3'][0]
                free_knapsack_capacity -= decision*weight
            return stage,free_knapsack_capacity
        def get_next_decisions(self,current_state):
            stage,free_knapsack_capacity=current_state
            #print ('current state=',stage,free_knapsack_capacity)
            decisions=[]
            if stage==0: # decision for plant 1
                weight=self.problem['item 1'][0]
                revenue=self.problem['item 1'][1]
            elif stage==1:# decision for plant 2
                weight=self.problem['item 2'][0]
                revenue=self.problem['item 2'][1]
            elif stage==2:# decision for plant 2
                weight=self.problem['item 3'][0]
                revenue=self.problem['item 3'][1]
            else:
                return []
            decision=0 # we take no item
            while True:
                if decision*weight > free_knapsack_capacity:
                    break
                decisions.append((decision,revenue*decision))
                decision += 1
            #print ('decisions=',decisions)
            return decisions

    print ('=======KNAPSACK PROBLEM===========================')
    op=Knapsack()
    start_state=(0,5)
    end_state=(3,0)
    solution= op.longest_path(start_state,end_state) #
    print (solution)
    print ('==================================')
    #################################################################3
    #  DYNAMIC PROGRAMMING: Michael Trick problem nr.
    # EQUIPMENT REPLACEMENT
    '''
    Suppose a shop needs to have a certain machine over the next five year period.
    Each new machine costs $1000. The cost of maintaining the machine during its ith year of operation is as follows
    :60$  ,80$  and  120$. A machine may be kept up to three years before being traded in.
    The trade in value after i years is  800$, 600$ , and 500$ .
    How can the shop minimize costs over the five year period? (answer: cost=1280$)
    Five decisions need to be taken: each year, whether to buy or not a new machine.
    The state is the stage+age of the machine.
    The start state is 0,0
    the end state is 5,ANY==> 6,-1
    '''

    class EquipmentReplacement(Optimizer):
        maintenance_cost={  0: 60, # age, maintenance cost
                        1:80,
                        2:120
                        }
        market_value={  0: 1000, # age, trade-in value
                    1:800,
                    2:600,
                    3:500
                    }
        def get_state(self,past_decisions): # return the state corresponding to the decision path
            year=len(past_decisions)
            if year==6: # a fictituous state to avoid the use of ANY
                return 6,-1
            age=0
            for decision in past_decisions:
                if decision =='keep':
                    age += 1
                else: # sell, buy, trade
                    age= 1
            return year,age
        def get_next_decisions(self,current_state):
            year,age=current_state
            if age==-1: return []
            decisions=[]
            if year==0: # decision for year 1
                return [('buy',1000+self.maintenance_cost[0])] # only one possible decision
            if year==5:
                return [('sell',-self.market_value[age])]
            # decisions for years 2,3,4,5
            if age==3: # Only one possible choice, trade (=sell and buy)
                return [('trade',-self.market_value[age]+1000+self.maintenance_cost[0])]
            return  [('keep',self.maintenance_cost[age]),
                    ('trade',-self.market_value[age]+1000+self.maintenance_cost[0])
                            ]

    print ('=======EQUIPMENT REPLACEMENT PROBLEM===========================')
    op=EquipmentReplacement(10000) # the offset argument is necessary since we have negative costs
    start_state=(0,0)
    end_state=(6,-1)
    #for solution in op.shortest_path(start_state,end_state): print solution #
    print ('==================================')
    ##############################################################
    class MyOptimizer6(Optimizer):
        G = {
            'a':[('b',10), ('f',5)],
            'b':[('c',10)],
            'c':[('t',4)], # b,c,t ==> 10+10+4=24
            'f':[('g',1)],
            'g':[('h',1)],
            'h':[('i',1)],
            'i': [('c',30)], # f,g,h,i,c,t ==> 5+1+1+1++30+4=42  THIS IS THE GOOD ONE !
                }
        def get_state(self,past_decisions): # return the state corresponding to the decision path
            return past_decisions[-1]
        def get_next_decisions(self,current_state):
            # return the possible decisions with associated cost, also defines the start state
            return self.G[current_state] if current_state in self.G else []

    print ('==========Longest========================')
    op = MyOptimizer6()
    print (op.longest_path('a','t'))
    print (op.longest_path('a','td'))

    ##########################################################################
    def sum_sq(arr):
        return sum([x*x for x in arr])

    class LeastSquareSegmenter(Optimizer):
        series=[10,20,34,50,60]
        series=[10,20,34,50,60,70,80]
        def SSD(self,start,end): # divide by  N to get the variance
            sum_end=sum(self.series[:end])
            sum_start=sum(self.series[:start])
            sum_start_end=sum_end-sum_start
            sumsq_end=sum_sq(self.series[:end])
            sumsq_start=sum_sq(self.series[:start])
            sumsq_start_end=sumsq_end-sumsq_start
            ssd= sumsq_start_end- (sum_start_end*sum_start_end)/(end-start)
            return ssd
        def get_state(self,past_decisions): # return the state corresponding to the decision path
            requested_nr_segments=self.start_state[0]
            nr_segments=requested_nr_segments-len(past_decisions)
            last_index= sum(len(decision) for decision in past_decisions)-1
            return nr_segments,last_index+1
        def get_next_decisions(self,current_state):
            nr_seg,j= current_state
            if nr_seg==1: # the final stage
                return [(self.series[j:],self.SSD(j,len(self.series)))]
            return [(self.series[j:i],self.SSD(j,i)) for i in range(j+1,len(self.series)-nr_seg+1)]

    print ("LEAST SQUARE SEGMENTATION")
    op=LeastSquareSegmenter()
    nr_segments=2
    start_state=(nr_segments,0)
    end_state=(0,ANY)
    #for solution in op.shortest_path(start_state,end_state): print solution
    #assert least_square_segmentation_problem(series,2)==(341, [[10, 20, 34],[50, 60]])
    #raise SystemExit

    ############################################################
    class BookMap(Optimizer):
        G = {   'arad': [('sibiu',140), ('timisoara',118),('zerind',75)],
            'bucharest': [('giurgiu',90), ('urzineci',85), ('fagaras',211),('pitesti',101)],
            'craiova': [('rimnicu',146), ('pitesti',138),('drobeta',120)],
            'drobeta':[('craiova',120),('mehadia',75)],
            'eforie':[('hirsova',86)],
            'fagaras':[('sibiu',99),('bucharest',211)],
            'giurgiu':[('bucharest',90)],
            'hirsova':[('eforie',86),('urzineci',98)],
            'lasi':[('neamt',87),('vaslui',92)],
            'lugoj':[('mehadia',70),('timisoara',111)],
            'mehadia':[('drobeta',75),('lugoj',70)],
            'neamt':[('lasi',87)],
            'oradea':[('zerind',71),('sibiu',151)],
            'pitesti':[('bucharest',101),('rimnicu',97),('craiova',138)],
            'rimnicu':[('pitesti',97),('sibiu',80),('craiova',146)],
            'sibiu':[('rimnicu',80),('arad',140),('oradea',151),('fagaras',99)],
            'timisoara':[('lugoj',111),('arad',118)],
            'urzineci':[('bucharest',85),('vaslui',142),('hirsova',98)],
            'vaslui':[('urzineci',142),('lasi',92)],
            'zerind':[('arad',75),('oradea',71)]
            }
        def get_state(self,past_decisions): # return the state corresponding to the decision path
            return past_decisions[-1]
        def get_next_decisions(self,current_state):
            return self.G[current_state] if current_state in self.G else []
        def get_heuristic_cost(self,city): # the heuristic function
            if city=='arad': return 366
            elif city=='bucharest': return 0
            elif city=='craiova': return 160
            elif city=='drobeta': return 242
            elif city=='eforie': return 161
            elif city=='fagaras': return 176
            elif city=='giurgiu': return 77
            elif city=='hirsova': return 151
            elif city=='lasi': return 226
            elif city=='lugoj': return 244
            elif city=='mehadia': return 241
            elif city=='neamt': return 234
            elif city=='oradea': return 380
            elif city=='pitesti': return 100
            elif city=='rimnicu': return 193
            elif city=='sibiu': return 253
            elif city=='timisoara': return 329
            elif city=='urzineci': return 80
            elif city=='vaslui': return 199
            elif city=='zerind': return 374
            else:
                print ("Unknown city=", city)
                raise "WRONG SPELLING FOR %s" % city

    op= BookMap()
    #for solution in op.shortest_path('oradea','bucharest'): print solution
    ############################################################
    # STUDENT EXAMINATION PROBLEM
    """A student is currently taking three courses. It is important that he not
    fail all of them. If the probability of failing French is p1, the probability of
    failing English is p2 , and the probability of failing Statistics is p3  ,
     then the probability of failing all of them is p1*p2*p3  .
    He has left himself with four hours to study. How should he minimize his
    probability of failing all his courses? The following gives the probability
    of failing each course given he studies for a certain number of hours on that
    subject """
    from math import exp
    class Student_problem(Optimizer):
        french=[0.8,0.7,0.65,0.62,0.6] # FAILURE PROB for 0, 1, 2, ... hours
        english=[0.75,0.7,0.67,0.65,0.62]
        statistics=[0.9,0.7,0.6,0.55,0.5]
        stages=[french,english,statistics]
        # first argument=stage, second argument=state
        def get_state(self,past_decisions): # return the state corresponding to the decision path
            stage=len(past_decisions)
            hours_to_spend=4-sum(past_decisions)
            return stage,hours_to_spend
        def get_next_decisions(self,current_state):
            stage,hours_to_spend= current_state
            #print stage, hours_to_spend
            if stage==0:
                return  [(number_hours,self.french[number_hours])
                        for number_hours in range(hours_to_spend+1)]
            if stage==1:
                return  [(number_hours,self.english[number_hours])
                        for number_hours in range(hours_to_spend+1)]
            if stage==2: # the final stage, use up all remaining hours
                return [(hours_to_spend,self.statistics[hours_to_spend])]
            return []
        def cost_operator(self, cost_uptonow, cost_succ):
            return cost_uptonow+log(self.offset*cost_succ)
        def real_cost(self,cost):
            return exp(cost-(log(self.offset)*len(self.decision_path)))
    #assert student_problem() == (0.28875000000000001, [1, 0, 3])
    op=Student_problem(10)
    start_state= 0,4
    end_state= 3,0
    #for solution in op.shortest_path(start_state,end_state): print solution
    #cost,path= op.shortest_path(start_state,end_state)
    #cost -= 3*log(10)
    #cost= exp(cost)
    #print cost, path
    ####################################################################
    class BestAlignment(Optimizer):
        def get_state(self,past_decisions): # return the state corresponding to the decision path
            string1=self.start_state[0]
            string2=self.start_state[1]
            len1=0
            len2=0
            for char1,char2 in past_decisions:
                if char1 != '=':
                    len1 +=1
                if char2 != '=':
                    len2 +=1
            remaining_string1=string1[len1:]
            remaining_string2=string2[len2:]
            return remaining_string1,remaining_string2
        def get_next_decisions(self,current_state):
            remaining_string1,remaining_string2= current_state
            if not remaining_string1 and not remaining_string2: # the final stage
                return [] # no possibility
            elif not remaining_string1:
                return [(("=",remaining_string2[0]),6)] # only one possibility
            elif not remaining_string2:
                return [((remaining_string1[0],"="),6)] # only one possibility
            else: # the other stages
                ch1=remaining_string1[0]
                ch2=remaining_string2[0]
                return [
                    ((ch1,ch2),0 if ch1==ch2 else 2), # first possibility
                    (("=",ch2),6), # second possibility
                    ((ch1,"="),6)# third possibility
                    ]
    str1='GAATTCAGTTA'
    str2='GGATCGA'
    op=BestAlignment()
    #for solution in op.shortest_path((str1,str2),("","")): print solution
    #raise SystemExit
    ######################################################################
    # reimplementation of the wikipedia example http://en.wikipedia.org/wiki/Viterbi_algorithm
    """
    Consider a primitive clinic in a village. People in the village are either
    healthy or have a fever. They can only tell if they have a fever by asking a
    doctor in the clinic. The wise doctor makes a diagnosis of fever by asking
    patients how they feel. Villagers only answer that they feel normal, dizzy,
    or cold. Suppose a patient comes to the clinic each day and tells the doctor
    how she feels. The doctor believes that the health condition of this patient
    operates as a discrete Markov chain. There are two states, "Healthy" and "Fever"
    , but the doctor cannot observe them directly, that is, they are hidden from
    him. On each day, there is a certain chance that the patient will tell the
    doctor she has one of the following feelings, depending on her health condition:
     "normal", "cold", or "dizzy". Those are the observations. The entire system
     is that of a hidden Markov model (HMM).
    The doctor knows the villager's general health condition, and what symptoms
    patients complain of with or without fever on average. In other words,
    the parameters of the HMM are known.
    """
    from math import log

    class HiddenMarkovModel(Optimizer):
        """
        Computes most probable state sequence, given Model and observations
        """
        def __init__(self):
            Optimizer.__init__(self,offset=1)
            self.hidden_states = ('Healthy', 'Fever')
            self.start_p = {'Healthy': 0.6, 'Fever': 0.4}
            self.trans_p = {
               'Healthy' : {'Healthy': 0.7, 'Fever': 0.3},
               'Fever' : {'Healthy': 0.4, 'Fever': 0.6},
               }
            self.emit_p = {
               'Healthy' : {'normal': 0.5, 'cold': 0.4, 'dizzy': 0.1},
               'Fever' : {'normal': 0.1, 'cold': 0.3, 'dizzy': 0.6},
               }
        def get_state(self,past_decisions): # return the state corresponding to the decision path
            if not past_decisions:
                return None
            stage=len(past_decisions)
            hidden_state= past_decisions[-1]
            return stage,hidden_state
        def get_next_decisions(self,current_state): # return (decision,cost)
            if current_state is None:
                return [(y,self.start_p[y]*self.emit_p[y][self.obs[0]]) for y in self.hidden_states]
            stage, y= current_state
            if stage==len(self.obs):
                return []
            #print ("stage=", current_state)
            #print [(y0,(self.trans_p[y0][y]*self.emit_p[y][self.obs[stage]])) for y0 in self.hidden_states]
            return [(y0,(self.trans_p[y][y0]*self.emit_p[y0][self.obs[stage]])) for y0 in self.hidden_states]
        def cost_operator(self, cost_uptonow, cost_succ):
            #return cost_uptonow+log(self.offset*cost_succ)  # minimize
            return cost_uptonow+log(self.offset/cost_succ)  # maximize
        def real_cost(self,cost):
            #return exp(cost-(log(self.offset)*len(self.decision_path))) # minimize
            return exp(-cost) # maximize
            return exp(-cost+(log(self.offset)*len(self.decision_path))) # maximize
        def get_most_probable_sequences(self, observations):
            self.obs=observations
            start_state= None
            end_state= len(observations),ANY
            for solution in self.shortest_path(start_state,end_state):
                yield solution # tuple (cost, decision_path)

    obs = ('normal', 'cold', 'dizzy')
    print("The observation is: ", obs)
    hmm=HiddenMarkovModel()
    print("THE MOST PROBABLE SEQUENCES ARE:")
    for seq in hmm.get_most_probable_sequences(obs): # THE FIRST ONE IS THE MOST PROBABLE
        print ("\t",seq)

    #This reveals that the observations ['normal', 'cold', 'dizzy'] were most likely
    # generated by states ['Healthy', 'Healthy', 'Fever']
    # The most probable next observation is:
    most_probable_observation=None
    most_probable_state=None
    best_prob=0
    for probable_next_observation in ('normal', 'cold', 'dizzy'):
        hmm2=HiddenMarkovModel()
        new_observations=obs+(probable_next_observation,)
        #print("The observation is: ", new_observations)
        for seq2 in hmm2.get_most_probable_sequences(new_observations):
            #print("probability=",seq2[0], "next state=",seq2[1][-1])
            if seq2[0]>best_prob:
                best_prob=seq2[0]
                most_probable_observation=probable_next_observation
                most_probable_state=seq2[1][-1]
            break
        #print("Probability of being ", probable_next_observation, "is",seq2)
    print("Most probable next observation=", most_probable_observation)
    print("Most probable next state=", most_probable_state)
    #raise SystemExit

    ############################################################
    import math
    from PIL import Image
    #from PIL.Image import core as _imaging
    Image.Image.__getitem__=Image.Image.getpixel
    Image.Image.__setitem__=Image.Image.putpixel
    def get_black_white(im_orig):
        im=im_orig.convert('L') # convert to gray levels
        # let us make the letters white with a black background
        im=im.point(lambda x: 255 if x<155 else 0) # a black & white image
        im=im.crop(im.getbbox())
        return im
    def enhance_black_white(im):
        # let us make the letters white with a black background
        im=im.point(lambda x: 0 if x<155 else 255) # a black & white image
        im=im.crop(im.getbbox())
        return im

    class MyOptimizer7(Optimizer):
        def __init__(self,xstart,xmax,ymax, im):
            self.xstart=xstart
            self.xmax=xmax
            self.ymax=ymax
            self.im=im
            Optimizer.__init__(self)
        def get_state(self,past_decisions): # return the state corresponding to the decision path
            return past_decisions[-1]
        def get_next_decisions(self,current_state): # return a list of (decision,cost)
            x,y=current_state  # THE DECISION PATH IS PART OF THE STATE!!!
            return [(next_state,self.get_cost(x,y,next_state))
                    for next_state in get_neighbours(x,y,self.xmax,self.ymax)
                        if next_state not in self.decision_path]
        def get_left_neighbours(self,point):
            (x,y)= point
            if x > 0 and y > 0 : yield x-1,y-1
            if x > 0: yield x-1,y
            if y < self.ymax and x > 0: yield x-1,y+1
        def get_right_neighbours(self,point):
            (x,y)= point
            if y<self.ymax: yield x,y+1
            if y < self.ymax and x < self.xmax: yield x+1,y+1
            if y < self.ymax and x > 0: yield x-1,y+1
        def bonus(self,x,y): # number of whites on the left
            sum=0
            for xp in range(x):
                sum += (1 if self.im[xp,y]==255 else 0)
            return sum
        def get_cost(self,x,y,next_state):
            xn,yn=next_state
            if self.im[xn,yn]==255: # these represent the text
                return 150
            # this is a black point
            assert self.im[xn,yn]==0,'VALUE=%d'% self.im[xn,yn]
            if yn>y: # we go upwards
                neighbours=[self.im[xp,yp] for (xp,yp) in self.get_left_neighbours((xn,yn))]
            else: # we go downwards
                neighbours=[self.im[xp,yp] for (xp,yp) in self.get_right_neighbours((xn,yn))]
            if neighbours.count(255)>1:
                #return 3-neighbours.count(255)
                return 1
            dist=5*math.sqrt((xn-x)*(xn-x)+(yn-y)*(yn-y))
            if self.bonus(x,y)< 5: dist=50
            return dist

    def get_neighbours(x,y,xmax,ymax):
        if y< ymax: yield x,y+1
        if y > 0: yield x,y-1
        if y>0 and x < xmax: yield x+1,y-1
        if x < xmax: yield x+1,y
        if y < ymax and x < xmax: yield x+1,y+1
        if x > 0 and y > 0 : yield x-1,y-1
        if x > 0: yield x-1,y
        if y < ymax and x > 0: yield x-1,y+1

    def myshortest_path6(image_file,outputfile,color=False):
        import os.path
        image_file=os.path.abspath(image_file)
        print ("IMAGE FILE=", image_file)
        im_orig=Image.open(image_file)
        if color:
            im=get_black_white(im_orig)
        else:
            im=enhance_black_white(im_orig)
        im.save(outputfile)
        xmax,ymax=im.size
        xmax -= 1
        ymax -= 1
        #fill
        for x in range(xmax):
            for y in range(ymax):
                if im[x,y]==0:
                    neighbours=[im[xp,yp] for (xp,yp) in get_neighbours(x,y,xmax,ymax)]
                    if neighbours.count(255)>5:
                        im[x,y]=255
        im.show()
        end_state=0,0
        print ('end state',end_state)
        xstart=5
        while im[xstart,ymax]==255:
            xstart+= 1
        start_state=(xstart,ymax)
        print ('start state', start_state)
        #print ('histogram=',im.histogram())
        op = MyOptimizer7(xstart,xmax,ymax,im)
        return next(op.shortest_path(start_state, end_state,allsolutions=False)) # ONLY TAKE THE BEST

    def show_path(im_file,path):
        im=Image.open(im_file)
        #for x,y in path:
        #   print x,y,'===>',im[x,y]
        tmp_im=im.convert('RGB')
        for x,y in path: # show the path in blue
            tmp_im[x,y]=(255,0,0)
        tmp_im.show()

    def split_two_images(im_file,path,out1,out2):
        im=Image.open(im_file)
        print ('format=',im.mode)
        im=enhance_black_white(im)
        xmax,ymax=im.size
        for x,y in path:
            for xp in range(x,xmax):
                im[xp,y]=0
        im=im.crop(im.getbbox())
        im.show()
        im.save(out1)
        im=Image.open(im_file)
        im=enhance_black_white(im)
        for x,y in path:
            for xp in range(x+1):
                im[xp,y]=0
        # let us make the letters white with a black background
        im=im.crop(im.getbbox())
        im.show()
        im.save(out2)

if False:
    cost,path= myshortest_path6('scult.jpeg','tmp/myscult.jpeg',color=True)
    print (cost,path)
    show_path('tmp/myscult.jpeg',path)
    split_two_images('tmp/myscult.jpeg',path,'tmp/s.jpeg','tmp/cult.jpeg')

    cost,path= myshortest_path6('tmp/cult.jpeg','tmp/mycult.jpeg')
    print (cost,path)
    show_path('tmp/mycult.jpeg',path)
    split_two_images('tmp/mycult.jpeg',path,'tmp/c.jpeg','tmp/ult.jpeg')

    cost,path= myshortest_path6('tmp/ult.jpeg','tmp/myult.jpeg')
    print (cost,path)
    show_path('tmp/myult.jpeg',path)
    split_two_images('tmp/myult.jpeg',path,'tmp/u.jpeg','tmp/lt.jpeg')

#################################################################################################
#### reimplementation of the wikipedia example http://en.wikipedia.org/wiki/Viterbi_algorithm ###
#################################################################################################
"""
Consider a primitive clinic in a village. People in the village are either
healthy or have a fever. They can only tell if they have a fever by asking a
doctor in the clinic. The wise doctor makes a diagnosis of fever by asking
patients how they feel. Villagers only answer that they feel normal, dizzy,
or cold. Suppose a patient comes to the clinic each day and tells the doctor
how she feels. The doctor believes that the health condition of this patient
operates as a discrete Markov chain. There are two states, "Healthy" and "Fever"
, but the doctor cannot observe them directly, that is, they are hidden from
him. On each day, there is a certain chance that the patient will tell the
doctor she has one of the following feelings, depending on her health condition:
 "normal", "cold", or "dizzy". Those are the observations. The entire system
 is that of a hidden Markov model (HMM).
The doctor knows the villager's general health condition, and what symptoms
patients complain of with or without fever on average. In other words,
the parameters of the HMM are known.
"""
print("#################################################")
print("HIDDEN MARKOV MODEL OPTIMIZER")
print("#################################################")
from math import log

class HiddenMarkovModel(Optimizer):
    """
    Computes most probable state sequence, given Model and observations
    """
    def __init__(self):
        # Optimizer.__init__(self,offset=1)
        super().__init__(offset=1)
        self.hidden_states = ('Healthy', 'Fever')
        self.start_p = {'Healthy': 0.6, 'Fever': 0.4}
        self.trans_p = {
           'Healthy' : {'Healthy': 0.7, 'Fever': 0.3},
           'Fever' : {'Healthy': 0.4, 'Fever': 0.6},
           }
        self.emit_p = {
           'Healthy' : {'normal': 0.5, 'cold': 0.4, 'dizzy': 0.1},
           'Fever' : {'normal': 0.1, 'cold': 0.3, 'dizzy': 0.6},
           }
    def get_state(self, past_decisions): # return the state corresponding to the decision path
        if not past_decisions:
            return 0, None
        stage=len(past_decisions)
        hidden_state= past_decisions[-1]
        return stage,hidden_state
    def get_next_decisions(self, current_state): # return (decision,cost)
        stage, hidden_state= current_state
        if stage==len(self.obs):
            return []
        observation=self.obs[stage]
        if stage==0:
            return [(y,self.start_p[y]*self.emit_p[y][observation]) for y in self.hidden_states]
        return [(y,(self.trans_p[hidden_state][y]*self.emit_p[y][observation])) for y in self.hidden_states]
    def cost_operator(self, cost_uptonow, cost_succ):
        return cost_uptonow+log(self.offset/cost_succ)  # maximize the probability !!!
        return cost_uptonow+log(self.offset*cost_succ)  # minimize
    # def real_cost(self,cost):
        # from math import exp
        # return exp(-cost) # maximize
        # return exp(-cost+(log(self.offset)*len(self.decision_path))) # maximize
        # return exp(cost-(log(self.offset)*len(self.decision_path))) # minimize
    def get_most_probable_sequences(self, observations):
        self.obs=observations
        start_state= 0, None
        end_state= len(observations),ANY
        for i,(cost,hidden_states_sequence) in enumerate(self.shortest_path(start_state,end_state)):
            if i==0:
                self.optimal_hidden_state_sequence= hidden_states_sequence
            # return probability instead of cost
            prob=self.get_probability(hidden_states_sequence)
            #print(cost,prob)
            yield prob,hidden_states_sequence
    def get_probability(self, hidden_states_sequence):
        y=hidden_states_sequence[0]
        prob = self.start_p[y]*self.emit_p[y][self.obs[0]]
        prev_state=y
        for y,obs in zip(hidden_states_sequence[1:],self.obs[1:]):
            prob *= self.trans_p[prev_state][y]*self.emit_p[y][obs]
            prev_state=y
        return prob
    def get_next_most_probable_state(self):
        prev_state=self.optimal_hidden_state_sequence[-1]
        best_prob=0
        for next_obs in ('normal', 'cold', 'dizzy'):
            for next_state in ('Healthy','Fever'):
                prob = self.trans_p[prev_state][next_state]*self.emit_p[next_state][next_obs]
                print(f"{next_obs=}, {next_state=}, {prob=:.3g}")
                if prob>best_prob:
                    best_prob=prob
                    best_state=next_state
                    best_obs=next_obs
        return best_state, best_obs

obs = ('normal', 'cold', 'dizzy')
print("The observation is: ", obs)
hmm=HiddenMarkovModel()
print("THE MOST PROBABLE SEQUENCES ARE: (first one is most probable)")
for prob,seq in hmm.get_most_probable_sequences(obs): # THE FIRST ONE IS THE MOST PROBABLE
    print (f"\t{seq=} {prob=:.3g}")
print('--'*40)
#This reveals that the observations ['normal', 'cold', 'dizzy'] were most likely
# generated by states ['Healthy', 'Healthy', 'Fever']
# The most probable next observation is:
hmm.get_next_most_probable_state()

zk='normal'
if 0: # https://www.wikiwand.com/en/Recursive_Bayesian_estimation
    self=ANY
    proba_z1_k1={} # prob(xk|z1:k-1)
    for xk in hmm.hidden_states:
        proba_z1_k1[xk]=0
        for xk1 in hmm.hidden_states:
            # prob(xk|z1:k-1)=Σp(xk|xk1)*p(xk1|z1:k-1)
            proba_z1_k1[xk]+= hmm.trans_p[xk1][xk]*00000
    for zk in ('normal', 'cold', 'dizzy'):
        # prob(zk|z1:k-1)=Σp(zk|xk)*p(xk|z1:k-1)
        prob_zk=sum((hmm.emit_p[xk][zk]*proba_z1_k1[xk]) for xk in hmm.hidden_states)
        print(f'prob {zk} is {prob_zk}')
