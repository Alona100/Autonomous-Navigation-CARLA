import carla
import time
import math
import heapq
import sys
import os

# התאמה לנתיב של CARLA
pythonapi_path = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
carla_path = os.path.join(pythonapi_path, "carla")
sys.path.insert(0, carla_path)

from agents.navigation.basic_agent import BasicAgent
from agents.navigation.local_planner import RoadOption


# =========================
# Helper functions
# =========================

def distance(loc1, loc2):
    return math.sqrt(
        (loc1.x - loc2.x) ** 2 +
        (loc1.y - loc2.y) ** 2 +
        (loc1.z - loc2.z) ** 2
    )


def destroy_existing_vehicles(world):
    vehicles = world.get_actors().filter("vehicle.*")

    for vehicle in vehicles:
        try:
            vehicle.destroy()
        except:
            pass

    time.sleep(1)


# =========================
# Build graph from CARLA map
# =========================

def build_graph(carla_map, resolution=2.0):
    topology = carla_map.get_topology()

    graph = {}
    waypoint_dict = {}
    edge_paths = {}

    for wp1, wp2 in topology:
        id1 = wp1.id
        id2 = wp2.id

        waypoint_dict[id1] = wp1
        waypoint_dict[id2] = wp2

        segment = [wp1]
        current_wp = wp1
        total_dist = 0.0

        # יוצרים נקודות ביניים אמיתיות על הכביש בין wp1 ל-wp2
        for _ in range(300):
            dist_to_end = distance(
                current_wp.transform.location,
                wp2.transform.location
            )

            if dist_to_end <= resolution + 1:
                break

            next_wps = current_wp.next(resolution)

            if not next_wps:
                break

            # בוחרים את ההמשך שהכי מתקרב לסוף הקטע
            next_wp = min(
                next_wps,
                key=lambda w: distance(w.transform.location, wp2.transform.location)
            )

            step_dist = distance(
                current_wp.transform.location,
                next_wp.transform.location
            )

            total_dist += step_dist
            segment.append(next_wp)
            current_wp = next_wp

        total_dist += distance(
            current_wp.transform.location,
            wp2.transform.location
        )

        segment.append(wp2)

        if id1 not in graph:
            graph[id1] = []

        graph[id1].append((id2, total_dist))
        edge_paths[(id1, id2)] = segment

    return graph, waypoint_dict, edge_paths


def find_nearest_node(location, waypoint_dict):
    nearest_id = None
    min_dist = float("inf")

    for node_id, wp in waypoint_dict.items():
        d = distance(location, wp.transform.location)

        if d < min_dist:
            min_dist = d
            nearest_id = node_id

    return nearest_id


# =========================
# Path reconstruction
# =========================

def reconstruct_path(previous, start, goal):
    path = []
    current = goal

    while current != start:
        path.append(current)

        if current not in previous:
            return []

        current = previous[current]

    path.append(start)
    path.reverse()

    return path


# =========================
# Dijkstra
# =========================

def dijkstra(graph, start, goal):
    queue = [(0, start)]
    distances = {start: 0}
    previous = {}
    visited = set()

    while queue:
        current_dist, current = heapq.heappop(queue)

        if current in visited:
            continue

        visited.add(current)

        if current == goal:
            break

        for neighbor, weight in graph.get(current, []):
            new_dist = current_dist + weight

            if neighbor not in distances or new_dist < distances[neighbor]:
                distances[neighbor] = new_dist
                previous[neighbor] = current
                heapq.heappush(queue, (new_dist, neighbor))

    path = reconstruct_path(previous, start, goal)

    return path, len(visited)


# =========================
# A*
# =========================

def astar(graph, waypoint_dict, start, goal):
    queue = [(0, start)]
    g_score = {start: 0}
    previous = {}
    visited = set()

    goal_location = waypoint_dict[goal].transform.location

    while queue:
        _, current = heapq.heappop(queue)

        if current in visited:
            continue

        visited.add(current)

        if current == goal:
            break

        for neighbor, weight in graph.get(current, []):
            new_g = g_score[current] + weight

            if neighbor not in g_score or new_g < g_score[neighbor]:
                g_score[neighbor] = new_g
                previous[neighbor] = current

                neighbor_location = waypoint_dict[neighbor].transform.location
                h = distance(neighbor_location, goal_location)

                f = new_g + h
                heapq.heappush(queue, (f, neighbor))

    path = reconstruct_path(previous, start, goal)

    return path, len(visited)


# =========================
# Path statistics
# =========================

def calculate_path_distance(path, waypoint_dict):
    total = 0.0

    if not path:
        return total

    for i in range(len(path) - 1):
        loc1 = waypoint_dict[path[i]].transform.location
        loc2 = waypoint_dict[path[i + 1]].transform.location
        total += distance(loc1, loc2)

    return total


def run_algorithm(algorithm_name, graph, waypoint_dict, start_node, goal_node):
    start_time = time.time()

    if algorithm_name == "astar":
        path, visited_nodes = astar(graph, waypoint_dict, start_node, goal_node)

    elif algorithm_name == "dijkstra":
        path, visited_nodes = dijkstra(graph, start_node, goal_node)

    else:
        raise ValueError("Unknown algorithm")

    end_time = time.time()

    path_distance = calculate_path_distance(path, waypoint_dict)

    return {
        "algorithm": algorithm_name,
        "path": path,
        "calculation_time": end_time - start_time,
        "path_distance": path_distance,
        "path_nodes": len(path),
        "visited_nodes": visited_nodes,
        "driving_time": 0,
        "arrived": False
    }


# =========================
# Drawing paths
# =========================

def offset_waypoint_location(waypoint, side_offset=0.0, z_offset=1.0):
    loc = waypoint.transform.location
    yaw = math.radians(waypoint.transform.rotation.yaw)

    right_x = -math.sin(yaw)
    right_y = math.cos(yaw)

    return carla.Location(
        x=loc.x + right_x * side_offset,
        y=loc.y + right_y * side_offset,
        z=loc.z + z_offset
    )


def draw_path(world, path, waypoint_dict, edge_paths, color, label, side_offset, z_offset):
    if not path:
        return

    for i in range(len(path) - 1):
        from_id = path[i]
        to_id = path[i + 1]

        segment = edge_paths.get(
            (from_id, to_id),
            [waypoint_dict[from_id], waypoint_dict[to_id]]
        )

        for j in range(len(segment) - 1):
            wp1 = segment[j]
            wp2 = segment[j + 1]

            loc1 = offset_waypoint_location(
                wp1,
                side_offset=side_offset,
                z_offset=z_offset
            )

            loc2 = offset_waypoint_location(
                wp2,
                side_offset=side_offset,
                z_offset=z_offset
            )

            world.debug.draw_line(
                loc1,
                loc2,
                thickness=0.30,
                color=color,
                life_time=180.0,
                persistent_lines=True
            )

    start_loc = offset_waypoint_location(
        waypoint_dict[path[0]],
        side_offset=side_offset,
        z_offset=z_offset + 1.0
    )

    goal_loc = offset_waypoint_location(
        waypoint_dict[path[-1]],
        side_offset=side_offset,
        z_offset=z_offset + 1.0
    )

    world.debug.draw_string(
        start_loc,
        label + " START",
        draw_shadow=True,
        color=color,
        life_time=180.0,
        persistent_lines=True
    )

    world.debug.draw_string(
        goal_loc,
        label + " GOAL",
        draw_shadow=True,
        color=color,
        life_time=180.0,
        persistent_lines=True
    )


# =========================
# Vehicle functions
# =========================

def path_to_plan(path, waypoint_dict, edge_paths):
    plan = []

    if not path:
        return plan

    for i in range(len(path) - 1):
        from_id = path[i]
        to_id = path[i + 1]

        segment = edge_paths.get(
            (from_id, to_id),
            [waypoint_dict[from_id], waypoint_dict[to_id]]
        )

        for wp in segment:
            if len(plan) == 0:
                plan.append((wp, RoadOption.LANEFOLLOW))
            else:
                last_wp = plan[-1][0]
                if last_wp.id != wp.id:
                    plan.append((wp, RoadOption.LANEFOLLOW))

    return plan


def make_agent(vehicle, path, waypoint_dict, edge_paths, speed):
    agent = BasicAgent(vehicle)

    try:
        agent.set_target_speed(speed)
    except:
        pass

    plan = path_to_plan(path, waypoint_dict, edge_paths)
    agent._local_planner.set_global_plan(plan)

    return agent


def agent_is_done(agent):
    try:
        return agent.done()
    except:
        return False


def shifted_transform(base_transform, forward_offset=0, right_offset=0, z_offset=0.5):
    yaw = math.radians(base_transform.rotation.yaw)

    forward_x = math.cos(yaw)
    forward_y = math.sin(yaw)

    right_x = -math.sin(yaw)
    right_y = math.cos(yaw)

    new_location = carla.Location(
        x=base_transform.location.x + forward_x * forward_offset + right_x * right_offset,
        y=base_transform.location.y + forward_y * forward_offset + right_y * right_offset,
        z=base_transform.location.z + z_offset
    )

    return carla.Transform(new_location, base_transform.rotation)


def spawn_vehicle_with_offsets(world, vehicle_bp, start_transform, offsets, name, color):
    if vehicle_bp.has_attribute("color"):
        vehicle_bp.set_attribute("color", color)

    for forward_offset, right_offset, z_offset in offsets:
        transform = shifted_transform(
            start_transform,
            forward_offset=forward_offset,
            right_offset=right_offset,
            z_offset=z_offset
        )

        vehicle = world.try_spawn_actor(vehicle_bp, transform)

        if vehicle is not None:
            print(name, "vehicle spawned")
            return vehicle

    raise RuntimeError("Could not spawn " + name + " vehicle")


# =========================
# Drive two vehicles
# =========================

def drive_two_vehicles(
        world,
        vehicle_astar,
        astar_result,
        vehicle_dijkstra,
        dijkstra_result,
        waypoint_dict,
        edge_paths
):
    path_astar = astar_result["path"]
    path_dijkstra = dijkstra_result["path"]

    if not path_astar:
        print("A* path was not found")
        return

    if not path_dijkstra:
        print("Dijkstra path was not found")
        return

    agent_astar = make_agent(
        vehicle_astar,
        path_astar,
        waypoint_dict,
        edge_paths,
        speed=25
    )

    agent_dijkstra = make_agent(
        vehicle_dijkstra,
        path_dijkstra,
        waypoint_dict,
        edge_paths,
        speed=25
    )

    final_location_astar = waypoint_dict[path_astar[-1]].transform.location
    final_location_dijkstra = waypoint_dict[path_dijkstra[-1]].transform.location

    max_distance = max(
        astar_result["path_distance"],
        dijkstra_result["path_distance"]
    )

    timeout = max(180, max_distance / 4 + 80)

    start_time = time.time()

    astar_finished = False
    dijkstra_finished = False

    print("\nBoth vehicles are driving now...")
    print("Blue vehicle = A*")
    print("Red vehicle = Dijkstra")

    while True:
        try:
            world.wait_for_tick()
        except:
            pass

        elapsed_time = time.time() - start_time

        # ---------- A* ----------
        if not astar_finished:
            if not vehicle_astar.is_alive:
                print("\nA* vehicle was destroyed before arrival")

                astar_finished = True
                astar_result["arrived"] = False
                astar_result["driving_time"] = elapsed_time

                print_result(astar_result)

            else:
                control_astar = agent_astar.run_step()
                vehicle_astar.apply_control(control_astar)

                current_location_astar = vehicle_astar.get_location()
                dist_astar = distance(current_location_astar, final_location_astar)

                if dist_astar < 15 or agent_is_done(agent_astar):
                    vehicle_astar.apply_control(
                        carla.VehicleControl(throttle=0.0, brake=1.0)
                    )

                    astar_finished = True
                    astar_result["arrived"] = True
                    astar_result["driving_time"] = elapsed_time

                    print("\nA* vehicle arrived to goal!")
                    print_result(astar_result)

        else:
            if vehicle_astar.is_alive:
                vehicle_astar.apply_control(
                    carla.VehicleControl(throttle=0.0, brake=1.0)
                )

        # ---------- Dijkstra ----------
        if not dijkstra_finished:
            if not vehicle_dijkstra.is_alive:
                print("\nDijkstra vehicle was destroyed before arrival")

                dijkstra_finished = True
                dijkstra_result["arrived"] = False
                dijkstra_result["driving_time"] = elapsed_time

                print_result(dijkstra_result)

            else:
                control_dijkstra = agent_dijkstra.run_step()
                vehicle_dijkstra.apply_control(control_dijkstra)

                current_location_dijkstra = vehicle_dijkstra.get_location()
                dist_dijkstra = distance(
                    current_location_dijkstra,
                    final_location_dijkstra
                )

                if dist_dijkstra < 15 or agent_is_done(agent_dijkstra):
                    vehicle_dijkstra.apply_control(
                        carla.VehicleControl(throttle=0.0, brake=1.0)
                    )

                    dijkstra_finished = True
                    dijkstra_result["arrived"] = True
                    dijkstra_result["driving_time"] = elapsed_time

                    print("\nDijkstra vehicle arrived to goal!")
                    print_result(dijkstra_result)

        else:
            if vehicle_dijkstra.is_alive:
                vehicle_dijkstra.apply_control(
                    carla.VehicleControl(throttle=0.0, brake=1.0)
                )

        if astar_finished and dijkstra_finished:
            print("\nBoth vehicles finished. Printing final comparison now...")
            return

        if elapsed_time > timeout:
            print("\nDriving timeout")

            if not astar_finished:
                astar_finished = True
                astar_result["arrived"] = False
                astar_result["driving_time"] = elapsed_time

                if vehicle_astar.is_alive:
                    vehicle_astar.apply_control(
                        carla.VehicleControl(throttle=0.0, brake=1.0)
                    )

                print("\nA* stopped because of timeout")
                print_result(astar_result)

            if not dijkstra_finished:
                dijkstra_finished = True
                dijkstra_result["arrived"] = False
                dijkstra_result["driving_time"] = elapsed_time

                if vehicle_dijkstra.is_alive:
                    vehicle_dijkstra.apply_control(
                        carla.VehicleControl(throttle=0.0, brake=1.0)
                    )

                print("\nDijkstra stopped because of timeout")
                print_result(dijkstra_result)

            return


# =========================
# Print results
# =========================

def print_result(result):
    print("\n--- Result ---")
    print("Algorithm:", result["algorithm"])
    print("Arrived:", result["arrived"])
    print("Calculation time:", round(result["calculation_time"], 5), "seconds")
    print("Driving time:", round(result["driving_time"], 2), "seconds")
    print("Path distance:", round(result["path_distance"], 2), "meters")
    print("Path nodes:", result["path_nodes"])
    print("Visited nodes:", result["visited_nodes"])


def print_comparison(astar_result, dijkstra_result):
    print("\n==============================")
    print("      FINAL COMPARISON")
    print("==============================")

    print("\nCalculation time:")
    print("A*:", round(astar_result["calculation_time"], 5), "seconds")
    print("Dijkstra:", round(dijkstra_result["calculation_time"], 5), "seconds")

    print("\nDriving time:")
    print("A*:", round(astar_result["driving_time"], 2), "seconds")
    print("Dijkstra:", round(dijkstra_result["driving_time"], 2), "seconds")

    print("\nPath distance:")
    print("A*:", round(astar_result["path_distance"], 2), "meters")
    print("Dijkstra:", round(dijkstra_result["path_distance"], 2), "meters")

    print("\nPath nodes:")
    print("A*:", astar_result["path_nodes"])
    print("Dijkstra:", dijkstra_result["path_nodes"])

    print("\nVisited nodes:")
    print("A*:", astar_result["visited_nodes"])
    print("Dijkstra:", dijkstra_result["visited_nodes"])

    print("\nArrived:")
    print("A*:", astar_result["arrived"])
    print("Dijkstra:", dijkstra_result["arrived"])

    print("\nBetter calculation time:")
    if astar_result["calculation_time"] < dijkstra_result["calculation_time"]:
        print("A*")
    elif dijkstra_result["calculation_time"] < astar_result["calculation_time"]:
        print("Dijkstra")
    else:
        print("Equal")

    print("\nShorter path:")
    if astar_result["path_distance"] < dijkstra_result["path_distance"]:
        print("A*")
    elif dijkstra_result["path_distance"] < astar_result["path_distance"]:
        print("Dijkstra")
    else:
        print("Equal")

    print("\nLess visited nodes:")
    if astar_result["visited_nodes"] < dijkstra_result["visited_nodes"]:
        print("A*")
    elif dijkstra_result["visited_nodes"] < astar_result["visited_nodes"]:
        print("Dijkstra")
    else:
        print("Equal")


# =========================
# Main
# =========================

def main():
    client = carla.Client("localhost", 2000)
    client.set_timeout(30.0)

    world = client.get_world()
    carla_map = world.get_map()

    destroy_existing_vehicles(world)

    blueprint_library = world.get_blueprint_library()
    vehicle_bp = blueprint_library.filter("model3")[0]

    spawn_points = carla_map.get_spawn_points()

    print("\nAvailable spawn points:")
    for i, sp in enumerate(spawn_points):
        loc = sp.location
        print(f"{i}: x={round(loc.x, 2)}, y={round(loc.y, 2)}, z={round(loc.z, 2)}")

    start_index = int(input("\nChoose start point index: "))
    goal_index = int(input("Choose goal point index: "))

    if start_index < 0 or start_index >= len(spawn_points):
        print("Invalid start point index")
        return

    if goal_index < 0 or goal_index >= len(spawn_points):
        print("Invalid goal point index")
        return

    start_transform = spawn_points[start_index]
    goal_transform = spawn_points[goal_index]

    print("\nBuilding graph from CARLA map...")
    graph, waypoint_dict, edge_paths = build_graph(carla_map)

    start_node = find_nearest_node(start_transform.location, waypoint_dict)
    goal_node = find_nearest_node(goal_transform.location, waypoint_dict)

    print("Start node:", start_node)
    print("Goal node:", goal_node)

    print("\nCalculating A* path...")
    astar_result = run_algorithm(
        "astar",
        graph,
        waypoint_dict,
        start_node,
        goal_node
    )

    print("Calculating Dijkstra path...")
    dijkstra_result = run_algorithm(
        "dijkstra",
        graph,
        waypoint_dict,
        start_node,
        goal_node
    )

    if not astar_result["path"]:
        print("A* did not find a path. Try different start/goal points.")
        return

    if not dijkstra_result["path"]:
        print("Dijkstra did not find a path. Try different start/goal points.")
        return

    # נתיב כחול ל-A*
    draw_path(
        world,
        astar_result["path"],
        waypoint_dict,
        edge_paths,
        carla.Color(0, 0, 255),
        "A*",
        side_offset=0.35,
        z_offset=1.0
    )

    # נתיב אדום ל-Dijkstra
    draw_path(
        world,
        dijkstra_result["path"],
        waypoint_dict,
        edge_paths,
        carla.Color(255, 0, 0),
        "Dijkstra",
        side_offset=-0.35,
        z_offset=1.25
    )

    vehicle_astar = None
    vehicle_dijkstra = None

    try:
        astar_offsets = [
            (0, 0, 0.5),
            (2, 0, 0.5),
            (-2, 0, 0.5),
            (0, 1.0, 0.5),
            (0, -1.0, 0.5)
        ]

        dijkstra_offsets = [
            (-10, 0, 0.5),
            (-12, 0, 0.5),
            (-8, 0, 0.5),
            (-10, 1.0, 0.5),
            (-10, -1.0, 0.5)
        ]

        vehicle_astar = spawn_vehicle_with_offsets(
            world,
            vehicle_bp,
            start_transform,
            astar_offsets,
            "A*",
            "0,0,255"
        )

        vehicle_dijkstra = spawn_vehicle_with_offsets(
            world,
            vehicle_bp,
            start_transform,
            dijkstra_offsets,
            "Dijkstra",
            "255,0,0"
        )

        spectator = world.get_spectator()
        spectator.set_transform(
            carla.Transform(
                start_transform.location + carla.Location(z=45),
                carla.Rotation(pitch=-90)
            )
        )

        world.debug.draw_string(
            vehicle_astar.get_location() + carla.Location(z=2),
            "A* VEHICLE",
            draw_shadow=True,
            color=carla.Color(0, 0, 255),
            life_time=180.0,
            persistent_lines=True
        )

        world.debug.draw_string(
            vehicle_dijkstra.get_location() + carla.Location(z=2),
            "DIJKSTRA VEHICLE",
            draw_shadow=True,
            color=carla.Color(255, 0, 0),
            life_time=180.0,
            persistent_lines=True
        )

        drive_two_vehicles(
            world,
            vehicle_astar,
            astar_result,
            vehicle_dijkstra,
            dijkstra_result,
            waypoint_dict,
            edge_paths
        )

        print_comparison(astar_result, dijkstra_result)

    finally:
        print("\nDestroying vehicles...")

        if vehicle_astar is not None and vehicle_astar.is_alive:
            vehicle_astar.destroy()

        if vehicle_dijkstra is not None and vehicle_dijkstra.is_alive:
            vehicle_dijkstra.destroy()

        print("Test finished.")


if __name__ == "__main__":
    main()